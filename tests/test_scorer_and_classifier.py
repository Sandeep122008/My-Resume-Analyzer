"""Unit tests for ML role classifier, composite scorer, and offline AI coach."""

from pathlib import Path

from src.ai.coach import generate_offline_coaching
from src.ml.classifier import predict_role, train_and_save_role_classifier
from src.ml.scorer import analyze_resume_against_jd


def test_role_classifier_predicts_expected_family(tmp_path: Path) -> None:
    model_path = tmp_path / "role_clf.joblib"
    artifact = train_and_save_role_classifier(model_path)
    assert artifact["metrics"]["cv_accuracy"] >= 0.75

    pred = predict_role(
        "SQL PostgreSQL Window Functions CTEs Power BI Tableau KPI dashboarding cohort analysis Excel",
        model_path=model_path,
    )
    assert pred.predicted_role == "Data Analyst"
    assert pred.confidence > 0.35


def test_composite_scorer_ranks_strong_match_higher() -> None:
    jd = """
    Required Qualifications:
    - 3+ years of experience in Python, SQL, Scikit-Learn, XGBoost, Statistics, Hypothesis Testing
    Preferred:
    - SHAP, Plotly
    """
    strong_resume = """
    Rohan Patel
    rohan@example.com
    SUMMARY
    Data Scientist with 4 years of experience in Python, SQL, Scikit-Learn, XGBoost, SHAP, and Statistics.
    SKILLS
    Python, SQL, Scikit-Learn, XGBoost, Statistics, Hypothesis Testing, SHAP, Plotly
    EXPERIENCE
    - Engineered XGBoost churn model improving ROC-AUC by 14% and saving $300k annually.
    - Executed 10+ A/B hypothesis testing experiments across 250k users.
    PROJECTS
    Predictive Churn Benchmark
    EDUCATION
    M.S. in Data Science
    """
    weak_resume = """
    Alex Doe
    SKILLS
    Microsoft Word, Photoshop
    EXPERIENCE
    - Managed office inventory.
    """

    strong_res = analyze_resume_against_jd(strong_resume, jd, use_gemini_embeddings=False)
    weak_res = analyze_resume_against_jd(weak_resume, jd, use_gemini_embeddings=False)

    assert strong_res.overall_score > weak_res.overall_score + 30
    assert strong_res.shortlist_flag == 1
    assert weak_res.shortlist_flag == 0
    assert strong_res.content_diagnostics is not None
    assert strong_res.sections_score > weak_res.sections_score

    coach = generate_offline_coaching(strong_res)
    assert len(coach.bullet_rewrites) >= 1
    assert len(coach.interview_questions) == 5
