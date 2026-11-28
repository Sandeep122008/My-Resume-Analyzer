"""Unit tests for NLP skill extraction, experience estimation, and bullet audits."""

from src.nlp.extractor import (
    audit_bullets,
    estimate_jd_min_experience,
    estimate_years_experience,
    extract_jd_skills,
    extract_skills,
)


def test_extract_skills_normalizes_aliases() -> None:
    text = "Built Postgres queries using CTEs, sklearn pipelines, PowerBI dashboards, and Pytest."
    names = {s.name for s in extract_skills(text)}
    assert {"PostgreSQL", "CTEs", "Scikit-Learn", "Power BI", "Pytest"}.issubset(names)


def test_extract_jd_skills_splits_required_and_preferred() -> None:
    jd = """
    Required Qualifications:
    - Python, SQL, Pandas, Scikit-Learn

    Preferred / Nice to Have:
    - Docker, Apache Airflow
    """
    tagged = dict((name, req) for name, _cat, req in extract_jd_skills(jd))
    assert tagged["Python"] == "required"
    assert tagged["SQL"] == "required"
    assert tagged["Docker"] == "preferred"
    assert tagged["Apache Airflow"] == "preferred"


def test_experience_and_impact_audit() -> None:
    text = "Data Scientist with 4.5 years of experience. Worked 2021 - 2025."
    assert estimate_years_experience(text) >= 4.0

    min_exp, seniority = estimate_jd_min_experience("Senior Data Analyst with 5+ years of experience")
    assert min_exp == 5.0
    assert seniority == "Senior"

    audits = audit_bullets(
        [
            "Engineered SQL pipelines reducing runtime by 45% across 2M rows.",
            "Helped team with weekly reporting tasks.",
        ]
    )
    assert audits[0].has_quantified_impact is True
    assert audits[0].has_action_verb is True
    assert audits[1].has_quantified_impact is False
