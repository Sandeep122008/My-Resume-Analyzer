"""FastAPI backend microservice exposing Resume Analyzer and SQL Analytics endpoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ai.coach import generate_ai_coaching, generate_offline_coaching
from src.db.repository import DatabaseRepository
from src.ml.scorer import analyze_resume_against_jd

app = FastAPI(
    title="Resume Analyzer & Talent Intelligence API",
    version="1.0.0",
    description="Python + SQL + ML + Gemini API microservice for resume scoring and analytics.",
)


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=20)
    jd_text: str = Field(..., min_length=20)
    use_gemini_embeddings: bool = True
    use_gemini_coach: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    result = analyze_resume_against_jd(
        req.resume_text,
        req.jd_text,
        use_gemini_embeddings=req.use_gemini_embeddings,
    )
    coach = (
        generate_ai_coaching(result, req.jd_text)
        if req.use_gemini_coach
        else generate_offline_coaching(result)
    )
    return {
        "candidate_name": result.parsed_resume.candidate_name,
        "predicted_role": result.role_prediction.predicted_role,
        "role_confidence": result.role_prediction.confidence,
        "overall_score": result.overall_score,
        "shortlist_flag": bool(result.shortlist_flag),
        "sub_scores": {
            "tfidf_similarity": result.similarity.tfidf_similarity,
            "semantic_similarity": result.similarity.semantic_similarity,
            "embedding_method": result.similarity.embedding_method,
            "skill_coverage": result.skill_coverage,
            "experience_score": result.experience_score,
            "impact_score": result.impact_score,
            "ats_completeness": result.ats_completeness,
        },
        "matched_skills": result.matched_skills,
        "missing_required_skills": result.missing_required_skills,
        "missing_preferred_skills": result.missing_preferred_skills,
        "coaching_plan": coach.model_dump(),
    }


@app.get("/analytics/rankings")
def get_rankings(limit: int = 20) -> list[dict]:
    repo = DatabaseRepository()
    if not repo.db_path.exists():
        raise HTTPException(status_code=404, detail="Database not initialized. Run data/seed_db.py first.")
    df = repo.query_df("SELECT * FROM vw_candidate_role_rankings LIMIT ?", (limit,))
    return df.to_dict(orient="records")


@app.get("/analytics/skill-gaps")
def get_skill_gaps(limit: int = 20) -> list[dict]:
    repo = DatabaseRepository()
    if not repo.db_path.exists():
        raise HTTPException(status_code=404, detail="Database not initialized. Run data/seed_db.py first.")
    df = repo.query_df("SELECT * FROM vw_skill_supply_demand_gap LIMIT ?", (limit,))
    return df.to_dict(orient="records")
