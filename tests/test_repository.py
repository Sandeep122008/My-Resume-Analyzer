"""Integration tests for SQL schema, views, and read-only SQL Explorer safety."""

from pathlib import Path

import pytest

from src.db.repository import DatabaseRepository


def test_repository_schema_views_and_readonly_guard(tmp_path: Path) -> None:
    repo = DatabaseRepository(db_path=tmp_path / "test.db")
    repo.init_db()

    resume_id = repo.save_resume(
        candidate_name="Test Candidate",
        email="test@example.com",
        source_filename="test.txt",
        predicted_role="Data Analyst",
        role_confidence=0.91,
        years_experience=3.0,
        education_level="Bachelor's",
        word_count=350,
        bullet_count=6,
        quantified_bullets_count=4,
        sections_detected=4,
        raw_text="Python SQL Tableau",
        skills_with_categories=[("Python", "Programming", 0.95), ("SQL", "SQL & Databases", 0.95)],
    )
    job_id = repo.save_job_description(
        title="Data Analyst",
        company="Acme",
        role_family="Data Analyst",
        min_experience=2.0,
        seniority_level="Mid-Level",
        raw_text="Requires Python SQL Tableau",
        skills_with_requirements=[("Python", "Programming", "required"), ("Tableau", "BI & Analytics", "required")],
    )
    repo.save_evaluation(
        resume_id=resume_id,
        job_id=job_id,
        overall_score=82.5,
        tfidf_similarity=74.0,
        semantic_similarity=81.0,
        skill_coverage=80.0,
        experience_score=100.0,
        impact_score=85.0,
        ats_completeness=90.0,
        matched_skills_count=1,
        missing_required_count=1,
        shortlist_flag=1,
    )

    rankings = repo.run_readonly_query("SELECT * FROM vw_candidate_role_rankings")
    assert len(rankings) == 1
    assert rankings.iloc[0]["role_rank"] == 1

    gaps = repo.run_readonly_query("SELECT * FROM vw_skill_supply_demand_gap")
    assert not gaps.empty

    with pytest.raises(ValueError):
        repo.run_readonly_query("DROP TABLE resumes")
    with pytest.raises(ValueError):
        repo.run_readonly_query("DELETE FROM evaluations")
