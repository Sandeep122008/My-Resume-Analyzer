"""Composite ATS & Fit scoring engine combining ML, NLP, and Data Science features."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config import SCORE_WEIGHTS, SHORTLIST_THRESHOLD
from src.ingestion.parser import ParsedResume, parse_resume_text
from src.ml.classifier import RolePrediction, predict_role
from src.ml.embeddings import SimilarityScores, compute_similarity_scores
from src.nlp.extractor import (
    BulletAudit,
    ContentDiagnostics,
    audit_bullets,
    compute_content_diagnostics,
    estimate_jd_min_experience,
    estimate_years_experience,
    extract_jd_skills,
    extract_skills,
)
from src.nlp.skill_taxonomy import SkillMatch


@dataclass
class AnalysisResult:
    """End-to-end resume analysis output."""

    parsed_resume: ParsedResume
    resume_skills: list[SkillMatch]
    jd_skills: list[tuple[str, str, str]]
    matched_skills: list[str]
    missing_required_skills: list[str]
    missing_preferred_skills: list[str]
    extra_resume_skills: list[str]
    years_experience: float
    jd_min_experience: float
    jd_seniority: str
    bullet_audits: list[BulletAudit]
    quantified_bullets_count: int
    similarity: SimilarityScores
    role_prediction: RolePrediction
    skill_coverage: float
    experience_score: float
    impact_score: float
    ats_completeness: float
    overall_score: float
    shortlist_flag: int
    content_diagnostics: ContentDiagnostics | None = None
    content_score: float = 0.0
    sections_score: float = 0.0
    recommendations: list[str] = field(default_factory=list)


def _compute_skill_coverage(
    resume_skill_names: set[str],
    jd_skills: list[tuple[str, str, str]],
) -> tuple[float, list[str], list[str], list[str]]:
    if not jd_skills:
        return 70.0, sorted(resume_skill_names), [], []

    total_weight = 0.0
    matched_weight = 0.0
    matched: list[str] = []
    missing_req: list[str] = []
    missing_pref: list[str] = []

    for skill_name, _cat, req_type in jd_skills:
        weight = 2.0 if req_type == "required" else 1.0
        total_weight += weight
        if skill_name in resume_skill_names:
            matched_weight += weight
            matched.append(skill_name)
        elif req_type == "required":
            missing_req.append(skill_name)
        else:
            missing_pref.append(skill_name)

    coverage = (matched_weight / total_weight) * 100.0 if total_weight > 0 else 0.0
    return round(coverage, 2), sorted(matched), sorted(missing_req), sorted(missing_pref)


def _compute_experience_score(candidate_years: float, jd_min_years: float) -> float:
    if jd_min_years <= 0:
        return 100.0 if candidate_years >= 1.0 else 80.0
    ratio = candidate_years / jd_min_years
    if ratio >= 1.0:
        return 100.0
    return round(max(20.0, ratio * 100.0), 2)


def _compute_impact_score(audits: list[BulletAudit]) -> tuple[float, int]:
    if not audits:
        return 35.0, 0
    quant_count = sum(1 for a in audits if a.has_quantified_impact)
    action_count = sum(1 for a in audits if a.has_action_verb)
    quant_ratio = quant_count / len(audits)
    action_ratio = action_count / len(audits)
    # Full marks when >=50% of bullets contain quantified impact & >=60% start with action verbs
    quant_component = min(1.0, quant_ratio / 0.50) * 70.0
    action_component = min(1.0, action_ratio / 0.60) * 30.0
    return round(quant_component + action_component, 2), quant_count


def _compute_ats_completeness(parsed: ParsedResume) -> float:
    score = 0.0
    expected_sections = {"summary", "skills", "experience", "education", "projects"}
    found_sections = set(parsed.sections.keys()) & expected_sections
    score += min(45.0, len(found_sections) * 11.25)

    if parsed.email:
        score += 15.0
    if 220 <= parsed.word_count <= 1100:
        score += 25.0
    elif parsed.word_count >= 120:
        score += 15.0
    if len(parsed.bullets) >= 4:
        score += 15.0
    elif len(parsed.bullets) >= 1:
        score += 8.0
    return round(min(100.0, score), 2)


def _build_deterministic_recommendations(
    missing_req: list[str],
    missing_pref: list[str],
    impact_score: float,
    quant_count: int,
    total_bullets: int,
    ats_score: float,
    parsed: ParsedResume,
) -> list[str]:
    recs: list[str] = []
    if missing_req:
        recs.append(f"Add verifiable project or work evidence for missing required skills: {', '.join(missing_req[:6])}.")
    if missing_pref:
        recs.append(f"Consider highlighting preferred skills if applicable: {', '.join(missing_pref[:5])}.")
    if impact_score < 70.0:
        recs.append(
            f"Only {quant_count} of {max(total_bullets, 1)} bullets include metrics. Add %, $, latency, or volume numbers."
        )
    if "projects" not in parsed.sections:
        recs.append("Include a dedicated 'Projects' section showcasing end-to-end Python/SQL/ML work.")
    if ats_score < 80.0 and not parsed.email:
        recs.append("Ensure contact email and clear standard headings (Summary, Skills, Experience, Education) are present.")
    if not recs:
        recs.append("Strong ATS alignment! Fine-tune your top 3 bullets to mirror the exact business metrics in the JD.")
    return recs


def analyze_resume_against_jd(
    resume_text: str,
    jd_text: str,
    *,
    filename: str | None = None,
    use_gemini_embeddings: bool = True,
) -> AnalysisResult:
    """Run the complete ingestion, NLP, ML, and composite scoring pipeline."""
    parsed = parse_resume_text(resume_text, filename=filename)
    resume_skills = extract_skills(parsed.raw_text)
    jd_skills = extract_jd_skills(jd_text)

    resume_skill_names = {s.name for s in resume_skills}
    jd_skill_names = {name for name, _, _ in jd_skills}

    skill_coverage, matched, missing_req, missing_pref = _compute_skill_coverage(
        resume_skill_names, jd_skills
    )
    extra_skills = sorted(resume_skill_names - jd_skill_names)

    years_exp = estimate_years_experience(parsed.raw_text)
    jd_min_exp, jd_seniority = estimate_jd_min_experience(jd_text)
    experience_score = _compute_experience_score(years_exp, jd_min_exp)

    bullet_audits = audit_bullets(parsed.bullets)
    impact_score, quant_count = _compute_impact_score(bullet_audits)
    ats_completeness = _compute_ats_completeness(parsed)

    expected_sections = {"summary", "skills", "experience", "education", "projects"}
    found_sections = set(parsed.sections.keys()) & expected_sections
    sections_score = round((len(found_sections) / len(expected_sections)) * 100.0, 1)

    diagnostics = compute_content_diagnostics(
        bullet_audits,
        word_count=parsed.word_count,
        has_email=bool(parsed.email),
        sections_count=len(found_sections),
    )
    content_score = round(0.55 * impact_score + 0.45 * ats_completeness, 1)

    similarity = compute_similarity_scores(
        parsed.raw_text, jd_text, use_gemini_embeddings=use_gemini_embeddings
    )
    role_prediction = predict_role(parsed.raw_text)

    overall = (
        SCORE_WEIGHTS["semantic_similarity"] * similarity.semantic_similarity
        + SCORE_WEIGHTS["skill_coverage"] * skill_coverage
        + SCORE_WEIGHTS["experience_fit"] * experience_score
        + SCORE_WEIGHTS["impact_density"] * impact_score
        + SCORE_WEIGHTS["ats_completeness"] * ats_completeness
    )
    overall_score = round(min(100.0, max(0.0, overall)), 2)
    shortlist_flag = 1 if overall_score >= SHORTLIST_THRESHOLD else 0

    recommendations = _build_deterministic_recommendations(
        missing_req=missing_req,
        missing_pref=missing_pref,
        impact_score=impact_score,
        quant_count=quant_count,
        total_bullets=len(bullet_audits),
        ats_score=ats_completeness,
        parsed=parsed,
    )

    return AnalysisResult(
        parsed_resume=parsed,
        resume_skills=resume_skills,
        jd_skills=jd_skills,
        matched_skills=matched,
        missing_required_skills=missing_req,
        missing_preferred_skills=missing_pref,
        extra_resume_skills=extra_skills,
        years_experience=years_exp,
        jd_min_experience=jd_min_exp,
        jd_seniority=jd_seniority,
        bullet_audits=bullet_audits,
        quantified_bullets_count=quant_count,
        similarity=similarity,
        role_prediction=role_prediction,
        skill_coverage=skill_coverage,
        experience_score=experience_score,
        impact_score=impact_score,
        ats_completeness=ats_completeness,
        overall_score=overall_score,
        shortlist_flag=shortlist_flag,
        content_diagnostics=diagnostics,
        content_score=content_score,
        sections_score=sections_score,
        recommendations=recommendations,
    )
