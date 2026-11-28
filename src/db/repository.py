"""SQLite / SQL repository for persistence and analytical BI queries."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.config import DB_PATH, SQL_DIR

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


class DatabaseRepository:
    """Manages relational persistence and read-only SQL analytics."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create schema tables and analytical views if not already present."""
        schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
        views_sql = (SQL_DIR / "analytics_views.sql").read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)
            conn.executescript(views_sql)

    def upsert_skill(self, conn: sqlite3.Connection, skill_name: str, category: str) -> int:
        row = conn.execute(
            "SELECT skill_id FROM skills WHERE skill_name = ?",
            (skill_name,),
        ).fetchone()
        if row:
            return int(row["skill_id"])
        cur = conn.execute(
            "INSERT INTO skills (skill_name, category) VALUES (?, ?)",
            (skill_name, category),
        )
        return int(cur.lastrowid)

    def save_resume(
        self,
        *,
        candidate_name: str,
        email: str | None,
        source_filename: str | None,
        predicted_role: str,
        role_confidence: float,
        years_experience: float,
        education_level: str,
        word_count: int,
        bullet_count: int,
        quantified_bullets_count: int,
        sections_detected: int,
        raw_text: str,
        skills_with_categories: list[tuple[str, str, float]],
    ) -> int:
        """Persist a parsed resume and its normalized skills."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO resumes (
                    candidate_name, email, source_filename, predicted_role,
                    role_confidence, years_experience, education_level,
                    word_count, bullet_count, quantified_bullets_count,
                    sections_detected, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_name,
                    email,
                    source_filename,
                    predicted_role,
                    role_confidence,
                    years_experience,
                    education_level,
                    word_count,
                    bullet_count,
                    quantified_bullets_count,
                    sections_detected,
                    raw_text,
                ),
            )
            resume_id = int(cur.lastrowid)
            for skill_name, category, confidence in skills_with_categories:
                skill_id = self.upsert_skill(conn, skill_name, category)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO resume_skills (resume_id, skill_id, confidence)
                    VALUES (?, ?, ?)
                    """,
                    (resume_id, skill_id, confidence),
                )
        return resume_id

    def save_job_description(
        self,
        *,
        title: str,
        company: str,
        role_family: str,
        min_experience: float,
        seniority_level: str,
        raw_text: str,
        skills_with_requirements: list[tuple[str, str, str]],
    ) -> int:
        """Persist a job description and its required/preferred skills."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO job_descriptions (
                    title, company, role_family, min_experience, seniority_level, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title, company, role_family, min_experience, seniority_level, raw_text),
            )
            job_id = int(cur.lastrowid)
            for skill_name, category, req_type in skills_with_requirements:
                skill_id = self.upsert_skill(conn, skill_name, category)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO job_skills (job_id, skill_id, requirement_type)
                    VALUES (?, ?, ?)
                    """,
                    (job_id, skill_id, req_type),
                )
        return job_id

    def save_evaluation(
        self,
        *,
        resume_id: int,
        job_id: int,
        overall_score: float,
        tfidf_similarity: float,
        semantic_similarity: float,
        skill_coverage: float,
        experience_score: float,
        impact_score: float,
        ats_completeness: float,
        matched_skills_count: int,
        missing_required_count: int,
        shortlist_flag: int,
    ) -> int:
        """Persist a resume-job scoring evaluation."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluations (
                    resume_id, job_id, overall_score, tfidf_similarity,
                    semantic_similarity, skill_coverage, experience_score,
                    impact_score, ats_completeness, matched_skills_count,
                    missing_required_count, shortlist_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resume_id,
                    job_id,
                    overall_score,
                    tfidf_similarity,
                    semantic_similarity,
                    skill_coverage,
                    experience_score,
                    impact_score,
                    ats_completeness,
                    matched_skills_count,
                    missing_required_count,
                    shortlist_flag,
                ),
            )
            return int(cur.lastrowid)

    def get_summary_counts(self) -> dict[str, Any]:
        """Return headline KPI counts for dashboard cards."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM resumes) AS total_resumes,
                    (SELECT COUNT(*) FROM job_descriptions) AS total_jobs,
                    (SELECT COUNT(*) FROM evaluations) AS total_evaluations,
                    (SELECT COUNT(*) FROM skills) AS tracked_skills,
                    COALESCE((SELECT ROUND(AVG(overall_score), 1) FROM evaluations), 0.0) AS avg_score,
                    COALESCE((SELECT ROUND(100.0 * AVG(shortlist_flag), 1) FROM evaluations), 0.0) AS shortlist_rate
                """
            ).fetchone()
        return dict(row) if row else {}

    def query_df(self, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
        """Execute an internal parameterized query and return a DataFrame."""
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def run_readonly_query(self, sql: str) -> pd.DataFrame:
        """Execute a user-provided read-only SELECT/WITH query safely."""
        cleaned = sql.strip().rstrip(";")
        if not cleaned:
            raise ValueError("SQL query cannot be empty.")
        if ";" in cleaned:
            raise ValueError("Only a single SQL statement is allowed.")
        upper_start = cleaned.lstrip().upper()
        if not (upper_start.startswith("SELECT") or upper_start.startswith("WITH")):
            raise ValueError("Only SELECT or WITH (CTE) queries are permitted in the SQL Explorer.")
        if _FORBIDDEN_SQL_PATTERN.search(cleaned):
            raise ValueError("Mutating or DDL SQL keywords are blocked in read-only mode.")

        with self.connect() as conn:
            return pd.read_sql_query(cleaned, conn)
