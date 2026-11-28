"""Structured AI Resume & Interview Coach using the Google GenAI Interactions API."""

from __future__ import annotations

import logging
import os
from typing import List

from pydantic import BaseModel, Field

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.ml.scorer import AnalysisResult

logger = logging.getLogger(__name__)


class BulletRewrite(BaseModel):
    """Before/after resume bullet improvement."""

    original: str = Field(description="Original resume bullet or weak phrase.")
    improved: str = Field(description="Rewritten STAR/XYZ bullet with action verb and measurable impact placeholder or metric.")
    rationale: str = Field(description="Why this rewrite improves ATS and recruiter impact.")


class CoachingPlan(BaseModel):
    """Structured resume critique and interview preparation plan."""

    executive_summary: str = Field(description="2-3 sentence candid fit assessment for the target job.")
    strengths: List[str] = Field(description="Top 3-4 candidate strengths aligned with the JD.")
    critical_gaps: List[str] = Field(description="Top 3-4 actionable gaps to close.")
    bullet_rewrites: List[BulletRewrite] = Field(description="3 concrete bullet-point rewrites.")
    upskilling_roadmap: List[str] = Field(description="3-4 concrete portfolio/upskilling actions for missing skills.")
    interview_questions: List[str] = Field(description="5 role-specific technical/behavioral interview questions.")
    provider: str = Field(default="offline-rule-engine", description="Source engine that produced this plan.")


def generate_offline_coaching(analysis: AnalysisResult) -> CoachingPlan:
    """Deterministic fallback coaching plan when Gemini API is unavailable or disabled."""
    weak_bullets = [b.text for b in analysis.bullet_audits if not b.has_quantified_impact][:3]
    if not weak_bullets:
        weak_bullets = [b.text for b in analysis.bullet_audits[:3]]
    if not weak_bullets:
        weak_bullets = [
            "Built Python and SQL scripts for data processing and reporting.",
            "Created machine learning models and dashboards for business teams.",
        ]

    rewrites = [
        BulletRewrite(
            original=bullet,
            improved=(
                f"Engineered and automated {bullet[0].lower() + bullet[1:] if len(bullet) > 1 else bullet} "
                "— reducing manual effort by [X]% and improving stakeholder decision speed."
            ),
            rationale="Leads with a strong engineering verb and explicitly ties technical output to measurable business impact.",
        )
        for bullet in weak_bullets[:3]
    ]

    missing_top = analysis.missing_required_skills[:4] or analysis.missing_preferred_skills[:4]
    matched_top = analysis.matched_skills[:5]

    return CoachingPlan(
        executive_summary=(
            f"Candidate scores {analysis.overall_score:.1f}/100 against the target JD "
            f"(Predicted Role: {analysis.role_prediction.predicted_role}). "
            f"Skill coverage is {analysis.skill_coverage:.1f}% with {analysis.quantified_bullets_count} quantified bullets."
        ),
        strengths=[
            f"Matched core skills: {', '.join(matched_top)}" if matched_top else "Relevant foundational profile.",
            f"Estimated {analysis.years_experience:.1f} years of experience aligned with {analysis.jd_seniority} expectations.",
            f"ATS formatting completeness scored {analysis.ats_completeness:.1f}/100.",
        ],
        critical_gaps=(
            [f"Missing required skill coverage for: {', '.join(missing_top)}."]
            if missing_top
            else ["No major required-skill gaps detected; focus on deeper metric quantification."]
        )
        + analysis.recommendations[:2],
        bullet_rewrites=rewrites,
        upskilling_roadmap=[
            f"Build a focused mini-project demonstrating {skill} with SQL/Python integration and document KPI outcomes."
            for skill in (missing_top[:3] or ["SQL Window Functions", "ML Model Evaluation", "Interactive BI Dashboards"])
        ],
        interview_questions=[
            f"Walk me through an end-to-end project where you used {', '.join(matched_top[:2]) or 'Python and SQL'} to solve a business problem.",
            "How do you handle data quality anomalies, missing values, and schema drift before modeling or reporting?",
            f"If asked to ramp up quickly on {missing_top[0] if missing_top else 'A/B testing and cohort analysis'}, how would you apply it here?",
            "How do you choose between a simpler interpretable baseline model and a more complex ML model?",
            "Describe a metric or dashboard you built that directly changed a stakeholder decision.",
        ],
        provider="offline-rule-engine",
    )


def generate_ai_coaching(
    analysis: AnalysisResult,
    jd_text: str,
    *,
    api_key: str | None = None,
    model_name: str | None = None,
) -> CoachingPlan:
    """Generate structured coaching feedback using the Gemini Interactions API."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "") or GEMINI_API_KEY).strip()
    model = (model_name or os.getenv("GEMINI_MODEL", "") or GEMINI_MODEL).strip() or "gemini-4-hydrogen"
    if not key:
        return generate_offline_coaching(analysis)

    bullets_sample = "\n".join(f"- {b.text}" for b in analysis.bullet_audits[:8]) or "(No bullet points detected)"
    prompt = f"""
Analyze this candidate's fit for the target Job Description using the deterministic ML/NLP telemetry below.

=== DETERMINISTIC TELEMETRY ===
Candidate Name: {analysis.parsed_resume.candidate_name}
Predicted Role Family: {analysis.role_prediction.predicted_role} ({analysis.role_prediction.confidence:.0%} confidence)
Overall Composite Score: {analysis.overall_score}/100
- Semantic Similarity: {analysis.similarity.semantic_similarity}/100 ({analysis.similarity.embedding_method})
- TF-IDF Similarity: {analysis.similarity.tfidf_similarity}/100
- Skill Coverage: {analysis.skill_coverage}/100
- Experience Alignment: {analysis.experience_score}/100 ({analysis.years_experience} yrs vs JD {analysis.jd_min_experience} yrs)
- Quantified Impact Score: {analysis.impact_score}/100 ({analysis.quantified_bullets_count} quantified bullets)
Matched Skills: {', '.join(analysis.matched_skills) or 'None'}
Missing Required Skills: {', '.join(analysis.missing_required_skills) or 'None'}
Missing Preferred Skills: {', '.join(analysis.missing_preferred_skills) or 'None'}

=== RESUME BULLETS ===
{bullets_sample}

=== RESUME EXCERPT ===
{analysis.parsed_resume.raw_text[:4500]}

=== TARGET JOB DESCRIPTION ===
{jd_text[:3500]}
""".strip()

    try:
        from google import genai

        client = genai.Client(api_key=key, http_options={"timeout": 25})
        interaction = client.interactions.create(
            model=model,
            system_instruction=(
                "You are a principal Data Science, Analytics, and AI Engineering hiring manager. "
                "Be specific, candid, and practical. Never invent experience the candidate does not have; "
                "use [X%] or [metric] placeholders when suggesting quantified rewrites if exact numbers are missing."
            ),
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": CoachingPlan.model_json_schema(),
            },
        )
        plan = CoachingPlan.model_validate_json(interaction.output_text)
        plan.provider = model
        return plan
    except Exception as exc:
        logger.warning("Gemini AI coach failed (%s); returning offline fallback.", exc)
        return generate_offline_coaching(analysis)
