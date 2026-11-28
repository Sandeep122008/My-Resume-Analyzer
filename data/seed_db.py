"""Seed the SQLite database with realistic resumes, JDs, and cross-role evaluations."""

from __future__ import annotations

import random

from src.config import SAMPLE_JDS_DIR, SAMPLE_RESUMES_DIR
from src.db.repository import DatabaseRepository
from src.ingestion.parser import parse_resume_text
from src.ml.classifier import train_and_save_role_classifier
from src.ml.scorer import analyze_resume_against_jd
from src.nlp.extractor import estimate_jd_min_experience, extract_jd_skills

_SYNTHETIC_PROFILES = [
    ("Aarav Mehta", "Data Analyst", 1.5, "Bachelor's", "SQL Excel Tableau KPI Reporting Data Visualization Pandas Python Cohort Analysis", 3, 8),
    ("Priya Nair", "Data Analyst", 4.2, "Master's", "SQL PostgreSQL BigQuery Window Functions CTEs Power BI Tableau A/B Testing Hypothesis Testing Python Pandas", 6, 10),
    ("Vikram Rao", "Data Analyst", 2.8, "Bachelor's", "SQL MySQL Excel Power BI KPI Reporting Data Analysis Python Matplotlib", 4, 8),
    ("Neha Kapoor", "Data Analyst", 5.5, "Master's", "SQL BigQuery Snowflake Window Functions CTEs Looker Tableau A/B Testing Cohort Analysis Python Pandas Stats", 7, 11),
    ("Siddharth Verma", "Data Scientist", 3.2, "Master's", "Python SQL Scikit-Learn XGBoost Feature Engineering Statistics Hypothesis Testing A/B Testing SHAP Pandas", 5, 9),
    ("Kavya Krishnan", "Data Scientist", 1.2, "Master's", "Python Pandas NumPy Scikit-Learn Regression Analysis Data Visualization SQL Jupyter", 2, 7),
    ("Arjun Deshmukh", "Data Scientist", 6.0, "PhD", "Python SQL PostgreSQL LightGBM XGBoost Time Series Forecasting Bayesian Statistics SHAP Model Evaluation A/B Testing", 8, 12),
    ("Divya Menon", "Data Scientist", 2.6, "Master's", "Python R SQL Statistics Clustering Regression Analysis Scikit-Learn SciPy", 4, 8),
    ("Rahul Joshi", "ML Engineer", 4.5, "Master's", "Python PyTorch Transformers Sentence Transformers LLMs RAG Gemini API FastAPI Docker SQL MLflow AWS", 6, 10),
    ("Sneha Kulkarni", "ML Engineer", 1.8, "Bachelor's", "Python Scikit-Learn TensorFlow NLP spaCy FastAPI Git Docker", 3, 7),
    ("Aditya Sen", "ML Engineer", 5.2, "Master's", "Python PyTorch HuggingFace LLMs RAG Prompt Engineering FastAPI Docker CI/CD MLflow PostgreSQL GCP", 7, 11),
    ("Ishita Bose", "Python Developer", 3.0, "Bachelor's", "Python FastAPI Flask SQLAlchemy PostgreSQL REST APIs Pytest OOP Docker Git CI/CD", 5, 9),
    ("Manish Tiwari", "Python Developer", 1.0, "Bachelor's", "Python Flask SQLite REST APIs Git Pandas Unit Testing", 2, 6),
    ("Tanvi Kulkarni", "Data Engineer", 4.0, "Bachelor's", "Python SQL PostgreSQL ETL Apache Airflow PySpark dbt Snowflake BigQuery Data Modeling Docker", 6, 10),
    ("Nikhil Bansal", "Data Engineer", 2.5, "Bachelor's", "Python SQL ETL BigQuery Airflow Pandas PostgreSQL Git", 4, 8),
    ("Shruti Agarwal", "Data Analyst", 0.8, "Bachelor's", "Excel SQL MySQL Power BI Data Analysis Python", 1, 6),
    ("Kunal Shah", "Data Scientist", 4.8, "Master's", "Python SQL BigQuery Scikit-Learn XGBoost A/B Testing Time Series Forecasting SHAP Feature Engineering", 6, 10),
    ("Pooja Reddy", "ML Engineer", 3.6, "Master's", "Python PyTorch NLP Transformers Sentence Transformers FastAPI Docker PostgreSQL Pytest AWS", 5, 9),
]


def _build_synthetic_resume_text(
    name: str, role: str, years: float, edu: str, skills: str, quant_bullets: int, total_bullets: int
) -> str:
    bullets = []
    for i in range(total_bullets):
        if i < quant_bullets:
            bullets.append(
                f"- Delivered {role} initiative #{i + 1} using {skills.split()[0]} and {skills.split()[1]}, improving KPI efficiency by {12 + i * 4}% across 250k records."
            )
        else:
            bullets.append(
                f"- Collaborated with cross-functional stakeholders on {role} workflows utilizing {skills.split()[min(i, len(skills.split()) - 1)]}."
            )
    return "\n".join(
        [
            name,
            f"{name.lower().replace(' ', '.')}@example.com",
            "",
            "PROFESSIONAL SUMMARY",
            f"{role} with {years} years of experience specializing in {skills}.",
            "",
            "TECHNICAL SKILLS",
            skills,
            "",
            "WORK EXPERIENCE",
            f"{role} | TechCorp | {2026 - max(1, int(round(years)))} - Present",
            *bullets,
            "",
            "EDUCATION",
            f"{edu} in Data & Computer Science",
        ]
    )


def seed_database(reset: bool = True) -> dict[str, int]:
    """Initialize schema, train role classifier, and populate sample + synthetic cohort data."""
    repo = DatabaseRepository()
    if reset and repo.db_path.exists():
        repo.db_path.unlink()
    repo.init_db()
    train_and_save_role_classifier()

    jd_map: dict[str, tuple[int, str]] = {}
    jd_role_families = {
        "senior_data_analyst.txt": ("Senior Data Analyst — Growth & Product Analytics", "DataScale Commerce", "Data Analyst"),
        "applied_data_scientist.txt": ("Applied Data Scientist — Predictive Modeling", "FinCore AI", "Data Scientist"),
        "ai_ml_engineer.txt": ("AI / Machine Learning Engineer — NLP & GenAI", "VertexPulse Labs", "ML Engineer"),
        "python_backend_engineer.txt": ("Python Backend & Data Platform Engineer", "CloudHarbor Systems", "Python Developer"),
    }

    for fname, (title, company, role_family) in jd_role_families.items():
        jd_path = SAMPLE_JDS_DIR / fname
        if not jd_path.exists():
            continue
        jd_text = jd_path.read_text(encoding="utf-8")
        min_exp, seniority = estimate_jd_min_experience(jd_text)
        jd_skills = extract_jd_skills(jd_text)
        job_id = repo.save_job_description(
            title=title,
            company=company,
            role_family=role_family,
            min_experience=min_exp,
            seniority_level=seniority,
            raw_text=jd_text,
            skills_with_requirements=jd_skills,
        )
        jd_map[role_family] = (job_id, jd_text)

    resumes_to_seed: list[tuple[str | None, str]] = []
    for path in sorted(SAMPLE_RESUMES_DIR.glob("*.txt")):
        resumes_to_seed.append((path.name, path.read_text(encoding="utf-8")))

    for profile in _SYNTHETIC_PROFILES:
        resumes_to_seed.append((None, _build_synthetic_resume_text(*profile)))

    rng = random.Random(42)
    eval_count = 0
    resume_count = 0

    for filename, text in resumes_to_seed:
        parsed = parse_resume_text(text, filename=filename)
        # Pick primary target JD + 1 cross-role JD for rich cohort comparisons
        first_pass_role = None
        # Evaluate against each matching JD cleanly using offline LSA+TF-IDF for fast deterministic seed
        temp_analysis = analyze_resume_against_jd(
            text,
            next(iter(jd_map.values()))[1],
            filename=filename,
            use_gemini_embeddings=False,
        )
        first_pass_role = temp_analysis.role_prediction.predicted_role

        resume_id = repo.save_resume(
            candidate_name=parsed.candidate_name,
            email=parsed.email,
            source_filename=filename,
            predicted_role=first_pass_role,
            role_confidence=temp_analysis.role_prediction.confidence,
            years_experience=temp_analysis.years_experience,
            education_level=parsed.education_level,
            word_count=parsed.word_count,
            bullet_count=len(parsed.bullets),
            quantified_bullets_count=temp_analysis.quantified_bullets_count,
            sections_detected=len(parsed.sections),
            raw_text=parsed.raw_text,
            skills_with_categories=[
                (s.name, s.category, s.confidence) for s in temp_analysis.resume_skills
            ],
        )
        resume_count += 1

        target_roles = list(jd_map.keys())
        primary_role = first_pass_role if first_pass_role in jd_map else "Python Developer"
        chosen_roles = [primary_role]
        other_roles = [r for r in target_roles if r != primary_role]
        if other_roles:
            chosen_roles.append(rng.choice(other_roles))

        for role_key in chosen_roles:
            job_id, jd_text = jd_map[role_key]
            res = analyze_resume_against_jd(
                text, jd_text, filename=filename, use_gemini_embeddings=False
            )
            repo.save_evaluation(
                resume_id=resume_id,
                job_id=job_id,
                overall_score=res.overall_score,
                tfidf_similarity=res.similarity.tfidf_similarity,
                semantic_similarity=res.similarity.semantic_similarity,
                skill_coverage=res.skill_coverage,
                experience_score=res.experience_score,
                impact_score=res.impact_score,
                ats_completeness=res.ats_completeness,
                matched_skills_count=len(res.matched_skills),
                missing_required_count=len(res.missing_required_skills),
                shortlist_flag=res.shortlist_flag,
            )
            eval_count += 1

    return {"resumes": resume_count, "jobs": len(jd_map), "evaluations": eval_count}


if __name__ == "__main__":
    summary = seed_database(reset=True)
    print(f"Seeded database: {summary}")
