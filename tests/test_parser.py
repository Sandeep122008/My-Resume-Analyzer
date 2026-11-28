"""Unit tests for document parsing and section segmentation."""

from src.ingestion.cleaner import extract_bullets, normalize_text
from src.ingestion.parser import parse_resume_text


def test_normalize_and_bullets() -> None:
    raw = "  Line one\r\n\r\n\r\n• Built ETL pipeline cutting latency by 40%.\n- Trained XGBoost churn model."
    norm = normalize_text(raw)
    assert "\r" not in norm
    bullets = extract_bullets(norm)
    assert len(bullets) == 2
    assert bullets[0].startswith("Built ETL pipeline")


def test_parse_resume_sections_and_metadata() -> None:
    sample = """
    Priya Nair
    priya.nair@example.com

    PROFESSIONAL SUMMARY
    Data Analyst with 4 years of experience.

    TECHNICAL SKILLS
    Python, SQL, PostgreSQL, Power BI

    WORK EXPERIENCE
    - Built SQL window function pipelines reducing query latency by 35%.

    EDUCATION
    M.S. in Data Science
    """
    parsed = parse_resume_text(sample, filename="priya.txt")
    assert parsed.candidate_name == "Priya Nair"
    assert parsed.email == "priya.nair@example.com"
    assert parsed.education_level == "Master's"
    assert {"summary", "skills", "experience", "education"}.issubset(parsed.sections.keys())
    assert len(parsed.bullets) == 1
