"""ResumeIQ — Production SaaS Frontend & Talent Intelligence Platform."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.charts import (
    make_confusion_matrix_chart,
    make_radar_chart,
    make_role_prob_chart,
    make_score_distribution_chart,
    make_skill_gap_chart,
)
from app.components.ui_blocks import (
    _clean_html,
    ensure_analysis_diagnostics,
    inject_saas_css,
    render_diagnostic_feed_item,
    render_left_score_card,
    render_skill_pills,
    render_top_navbar,
)
from data.seed_db import seed_database
from src.ai.coach import CoachingPlan, generate_ai_coaching, generate_offline_coaching
from src.config import GEMINI_API_KEY, SAMPLE_JDS_DIR, SAMPLE_RESUMES_DIR, SCORE_WEIGHTS
from src.db.repository import DatabaseRepository
from src.ingestion.parser import extract_text_from_bytes
from src.ml.classifier import ROLE_CLASSES, load_role_artifact
from src.ml.scorer import AnalysisResult, analyze_resume_against_jd
from src.nlp.extractor import estimate_jd_min_experience, extract_jd_skills

st.set_page_config(
    page_title="ResumeIQ — AI Resume Checker & Talent Analytics",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRESET_SQL_QUERIES: dict[str, str] = {
    "Candidate Role Rankings (Window Functions)": """SELECT
    role_family,
    role_rank,
    candidate_name,
    predicted_role,
    years_experience,
    overall_score,
    role_percentile,
    role_avg_score,
    shortlist_flag
FROM vw_candidate_role_rankings
ORDER BY role_family, role_rank
LIMIT 25;""",
    "Skill Supply vs. Demand Gap (CTEs)": """SELECT
    skill_name,
    category,
    job_demand_count,
    candidate_supply_count,
    demand_pct,
    supply_pct,
    gap_pct
FROM vw_skill_supply_demand_gap
ORDER BY gap_pct DESC
LIMIT 20;""",
    "Experience Cohort Shortlist Rates": """SELECT
    experience_cohort,
    evaluation_count,
    unique_candidates,
    avg_overall_score,
    avg_skill_coverage,
    avg_quantified_bullets,
    shortlist_rate_pct
FROM vw_experience_cohort_summary;""",
    "Role Benchmark KPIs": """SELECT * FROM vw_role_benchmark_kpis;""",
    "High-Impact Candidates Missing Top Skills": """WITH candidate_best AS (
    SELECT
        r.candidate_name,
        r.predicted_role,
        r.quantified_bullets_count,
        ROUND(MAX(e.overall_score), 2) AS best_score,
        MIN(e.missing_required_count) AS min_missing_req
    FROM resumes r
    JOIN evaluations e ON e.resume_id = r.resume_id
    GROUP BY r.resume_id
)
SELECT *
FROM candidate_best
WHERE best_score >= 65
ORDER BY best_score DESC, quantified_bullets_count DESC
LIMIT 15;""",
}


@st.cache_resource
def _bootstrap_warehouse() -> bool:
    repo = DatabaseRepository()
    if not repo.db_path.exists():
        seed_database(reset=True)
    else:
        repo.init_db()
        counts = repo.get_summary_counts()
        if counts.get("resumes", 0) == 0:
            seed_database(reset=False)
    load_role_artifact()
    return True


def _sync_streamlit_secrets() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"]).strip()
        if "GEMINI_MODEL" in st.secrets and str(st.secrets["GEMINI_MODEL"]).strip():
            os.environ["GEMINI_MODEL"] = str(st.secrets["GEMINI_MODEL"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()


def _load_sample_files(folder: Path) -> dict[str, Path]:
    if not folder.exists():
        return {}
    return {p.stem.replace("_", " ").title(): p for p in sorted(folder.glob("*.txt"))}


def _persist_evaluation(
    repo: DatabaseRepository,
    analysis: AnalysisResult,
    jd_text: str,
    jd_title: str,
) -> None:
    min_exp, seniority = estimate_jd_min_experience(jd_text)
    jd_skills = extract_jd_skills(jd_text)
    res_id = repo.save_resume(
        candidate_name=analysis.parsed_resume.candidate_name,
        email=analysis.parsed_resume.email,
        source_filename=analysis.parsed_resume.source_filename,
        predicted_role=analysis.role_prediction.predicted_role,
        role_confidence=analysis.role_prediction.confidence,
        years_experience=analysis.years_experience,
        education_level=analysis.parsed_resume.education_level,
        word_count=analysis.parsed_resume.word_count,
        bullet_count=len(analysis.parsed_resume.bullets),
        quantified_bullets_count=analysis.quantified_bullets_count,
        sections_detected=len(analysis.parsed_resume.sections),
        raw_text=analysis.parsed_resume.raw_text,
        skills_with_categories=[
            (s.name, s.category, s.confidence) for s in analysis.resume_skills
        ],
    )
    job_id = repo.save_job_description(
        title=jd_title or "Target Role",
        company="Target Company",
        role_family=analysis.role_prediction.predicted_role,
        min_experience=min_exp,
        seniority_level=seniority,
        raw_text=jd_text,
        skills_with_requirements=jd_skills,
    )
    repo.save_evaluation(
        resume_id=res_id,
        job_id=job_id,
        overall_score=analysis.overall_score,
        tfidf_similarity=analysis.similarity.tfidf_similarity,
        semantic_similarity=analysis.similarity.semantic_similarity,
        skill_coverage=analysis.skill_coverage,
        experience_score=analysis.experience_score,
        impact_score=analysis.impact_score,
        ats_completeness=analysis.ats_completeness,
        matched_skills_count=len(analysis.matched_skills),
        missing_required_count=len(analysis.missing_required_skills),
        shortlist_flag=analysis.shortlist_flag,
    )


def _build_markdown_report(analysis: AnalysisResult, coach: CoachingPlan, job_title: str) -> str:
    _, _, sections_score = ensure_analysis_diagnostics(analysis)
    bullets_md = "\n".join(
        f"- **Original:** {b.original}\n  - **Improved:** {b.improved}\n  - **Why:** {b.rationale}"
        for b in coach.bullet_rewrites
    )
    questions_md = "\n".join(f"{idx}. {q}" for idx, q in enumerate(coach.interview_questions, start=1))
    return f"""# ResumeIQ Diagnostic Report — {analysis.parsed_resume.candidate_name}

**Target Role:** {job_title}
**Predicted Profile:** {analysis.role_prediction.predicted_role} ({analysis.role_prediction.confidence:.0%})
**Overall Resume Score:** {analysis.overall_score:.0f} / 100

## Key Metrics
- **Skill Coverage:** {analysis.skill_coverage:.0f}%
- **Semantic Alignment:** {analysis.similarity.semantic_similarity:.0f}%
- **Experience Fit:** {analysis.experience_score:.0f}% ({analysis.years_experience} yrs vs {analysis.jd_min_experience} yrs target)
- **Quantified Impact:** {analysis.impact_score:.0f}% ({analysis.quantified_bullets_count} quantified bullets)
- **Sections Completeness:** {sections_score:.0f}%

## Skills Audit
- **Matched Skills:** {', '.join(analysis.matched_skills) or 'None'}
- **Missing Required Skills:** {', '.join(analysis.missing_required_skills) or 'None'}
- **Missing Preferred Skills:** {', '.join(analysis.missing_preferred_skills) or 'None'}

## Executive Summary
{coach.executive_summary}

### Bullet Point Rewrites
{bullets_md}

### Targeted Interview Questions
{questions_md}
"""


def _run_and_store_analysis(
    repo: DatabaseRepository,
    resume_text: str,
    jd_text: str,
    jd_title: str,
    filename: str | None,
    has_key: bool,
) -> None:
    analysis = analyze_resume_against_jd(
        resume_text,
        jd_text,
        filename=filename,
        use_gemini_embeddings=False,  # Fast, reliable, 100% free semantic scoring
    )
    coach = generate_ai_coaching(analysis, jd_text) if has_key else generate_offline_coaching(analysis)
    _persist_evaluation(repo, analysis, jd_text, jd_title)
    st.session_state["active_analysis"] = analysis
    st.session_state["active_coach"] = coach
    st.session_state["active_job_title"] = jd_title
    st.session_state["active_resume_text"] = resume_text
    st.session_state["active_jd_text"] = jd_text


def _render_resume_checker(repo: DatabaseRepository, has_key: bool) -> None:
    sample_resumes = _load_sample_files(SAMPLE_RESUMES_DIR)
    sample_jds = _load_sample_files(SAMPLE_JDS_DIR)

    # ------------------------------------------------------------------
    # STATE B: PRODUCTION RESULT VIEW (Jobalytics-style 2-column layout)
    # ------------------------------------------------------------------
    if "active_analysis" in st.session_state:
        analysis: AnalysisResult = st.session_state["active_analysis"]
        coach: CoachingPlan = st.session_state["active_coach"]
        job_title: str = st.session_state.get("active_job_title", "Target Role")

        top_bar_l, top_bar_r = st.columns([1.2, 3])
        with top_bar_l:
            if st.button("← Check another resume", type="secondary"):
                for k in ["active_analysis", "active_coach", "active_job_title", "active_resume_text", "active_jd_text"]:
                    st.session_state.pop(k, None)
                st.rerun()
        with top_bar_r:
            st.markdown(
                _clean_html(
                    f"""
                    <div style="display:flex;justify-content:flex-end;align-items:center;gap:10px;padding-top:4px;">
                        <span style="font-size:0.88rem;color:#64748b;">Candidate:</span>
                        <strong style="font-size:0.92rem;color:#0f172a;">{html.escape(analysis.parsed_resume.candidate_name)}</strong>
                        <span class="skill-chip chip-role">{html.escape(analysis.role_prediction.predicted_role)}</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        left_col, right_col = st.columns([1.02, 2.18], gap="large")

        with left_col:
            render_left_score_card(analysis)
            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            report_md = _build_markdown_report(analysis, coach, job_title)
            st.download_button(
                label="Download Diagnostic Report (.md)",
                data=report_md,
                file_name=f"resume_report_{analysis.parsed_resume.candidate_name.lower().replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with right_col:
            # 1. JOB MATCH CARD
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#eff6ff;color:#2563eb;">🎯</span>
                                <span>Job Match — {html.escape(job_title)}</span>
                            </div>
                            <span style="font-weight:700;color:#2563eb;font-size:0.95rem;">{analysis.skill_coverage:.0f}% Skill Match</span>
                        </div>
                        <div class="saas-progress-track">
                            <div class="saas-progress-fill" style="width:{min(100, int(analysis.skill_coverage))}%;background:#2563eb;"></div>
                        </div>
                        <div style="font-size:0.9rem;color:#475569;margin-bottom:10px;">
                            {html.escape(coach.executive_summary)}
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                render_skill_pills(f"Matched Skills ({len(analysis.matched_skills)})", analysis.matched_skills, "match")
                if analysis.missing_required_skills:
                    render_skill_pills(
                        f"Missing Required Skills ({len(analysis.missing_required_skills)})",
                        analysis.missing_required_skills,
                        "req",
                    )
                if analysis.missing_preferred_skills:
                    render_skill_pills(
                        f"Missing Preferred Skills ({len(analysis.missing_preferred_skills)})",
                        analysis.missing_preferred_skills,
                        "pref",
                    )

                with st.expander("Update job description & re-run match"):
                    new_title = st.text_input("Job Title", value=job_title, key="rematch_title")
                    new_jd = st.text_area(
                        "Job Description",
                        value=st.session_state.get("active_jd_text", ""),
                        height=150,
                        key="rematch_jd",
                    )
                    if st.button("See Job Match", type="primary", key="rematch_btn"):
                        if new_jd.strip():
                            with st.spinner("Updating job match..."):
                                _run_and_store_analysis(
                                    repo,
                                    st.session_state["active_resume_text"],
                                    new_jd,
                                    new_title,
                                    analysis.parsed_resume.source_filename,
                                    has_key,
                                )
                            st.rerun()

            # 2. CONTENT & IMPACT DIAGNOSTICS CARD
            diag, content_score, sections_score = ensure_analysis_diagnostics(analysis)
            bar_color = "#10b981" if content_score >= 75 else ("#f59e0b" if content_score >= 55 else "#ef4444")

            readability_row = render_diagnostic_feed_item(
                "✅" if (diag and diag.readability_issues == 0) else "⚠️",
                "ATS Readability",
                (
                    "Standard section headers, contact details, and clean structure detected — easy for ATS parsers to read."
                    if (diag and diag.readability_issues == 0)
                    else "Missing contact email or standard section headings. Use clear labels like Summary, Skills, Experience, and Education."
                ),
                "Keep a clean single-column layout without tables or text boxes.",
            )
            exp_row = render_diagnostic_feed_item(
                "✅" if analysis.experience_score >= 80 else "⚠️",
                "Experience Detail",
                f"Detected ~{analysis.years_experience:.1f} years of relevant experience against {analysis.jd_min_experience:.1f}+ years target ({analysis.jd_seniority}).",
                "Highlight your most relevant role impact near the top of your Experience section.",
            )
            quant_row = render_diagnostic_feed_item(
                "✅" if (diag and diag.unquantified_bullets == 0) else "❗",
                "Quantify Impact",
                (
                    f"Great job — all {len(analysis.bullet_audits)} bullet points include measurable impact."
                    if (diag and diag.unquantified_bullets == 0 and analysis.bullet_audits)
                    else f"{diag.unquantified_bullets if diag else 0} of {len(analysis.bullet_audits)} bullets lack measurable outcomes (%, $, time saved, or scale)."
                ),
                "Follow Action Verb + Task + Measurable Result (e.g., 'Reduced query latency by 42% across 1.2M rows').",
            )
            rep_detail = (
                "No overused starting verbs detected across your bullet points."
                if (not diag or not diag.repeated_verbs)
                else f"Repeated opening verbs detected: {', '.join(f'{v} ({c}x)' for v, c in diag.repeated_verbs.items())}."
            )
            rep_row = render_diagnostic_feed_item(
                "✅" if (not diag or diag.repetition_issues == 0) else "⚠️",
                "Repetition",
                rep_detail,
                "Vary strong action verbs such as Architected, Automated, Engineered, Forecasted, Optimized.",
            )
            len_row = render_diagnostic_feed_item(
                "✅" if (not diag or not diag.length_issue) else "⚠️",
                "Length",
                f"Word count is {analysis.parsed_resume.word_count} words ({'ideal 1–2 page ATS range' if (not diag or not diag.length_issue) else 'outside the ideal 250–1,000 word range'}).",
            )
            cons_row = render_diagnostic_feed_item(
                "✅" if (not diag or diag.bullet_consistency_issues == 0) else "⚠️",
                "Bullets Consistency",
                (
                    "Bullet points follow a consistent, concise action-oriented style."
                    if (not diag or diag.bullet_consistency_issues == 0)
                    else f"{diag.bullet_consistency_issues} bullets could start with stronger action verbs or more consistent length."
                ),
            )

            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#fef3c7;color:#d97706;">📄</span>
                                <span>Content</span>
                            </div>
                            <span style="font-weight:700;color:{bar_color};font-size:0.95rem;">{content_score:.0f}%</span>
                        </div>
                        <div class="saas-progress-track">
                            <div class="saas-progress-fill" style="width:{min(100, int(content_score))}%;background:{bar_color};"></div>
                        </div>
                        {readability_row}
                        {exp_row}
                        {quant_row}
                        {rep_row}
                        {len_row}
                        {cons_row}
                        """
                    ),
                    unsafe_allow_html=True,
                )

                with st.expander("View Bullet-by-Bullet Audit & Suggested Rewrites"):
                    for idx, rw in enumerate(coach.bullet_rewrites, start=1):
                        st.markdown(
                            _clean_html(
                                f"""
                                <div class="rewrite-card">
                                    <div class="rewrite-before"><strong>Original #{idx}:</strong> {html.escape(rw.original)}</div>
                                    <div class="rewrite-after"><strong>Suggested:</strong> {html.escape(rw.improved)}</div>
                                    <div class="rewrite-why">{html.escape(rw.rationale)}</div>
                                </div>
                                """
                            ),
                            unsafe_allow_html=True,
                        )
                    if analysis.bullet_audits:
                        audit_df = pd.DataFrame(
                            [
                                {
                                    "Quantified": "Yes" if b.has_quantified_impact else "Missing",
                                    "Action Verb": "Yes" if b.has_action_verb else "Weak",
                                    "Metrics": ", ".join(b.matched_metrics) or "—",
                                    "Bullet": b.text,
                                }
                                for b in analysis.bullet_audits
                            ]
                        )
                        st.dataframe(audit_df, use_container_width=True, hide_index=True)

            # 3. SECTIONS & PROFILE FIT CARD
            sec_color = "#10b981" if sections_score >= 80 else "#f59e0b"
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#ecfdf5;color:#059669;">📑</span>
                                <span>Sections & Role Profile</span>
                            </div>
                            <span style="font-weight:700;color:{sec_color};font-size:0.95rem;">{sections_score:.0f}%</span>
                        </div>
                        <div class="saas-progress-track">
                            <div class="saas-progress-fill" style="width:{min(100, int(sections_score))}%;background:{sec_color};"></div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                ch1, ch2 = st.columns(2)
                with ch1:
                    st.plotly_chart(make_radar_chart(analysis), use_container_width=True)
                with ch2:
                    st.plotly_chart(make_role_prob_chart(analysis.role_prediction.probabilities), use_container_width=True)

            # 4. INTERVIEW PREP & UPSKILLING CARD
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        """
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#eef2ff;color:#4f46e5;">💬</span>
                                <span>Action Plan & Interview Prep</span>
                            </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                u1, u2 = st.columns(2)
                with u1:
                    st.markdown("**Priority Improvements**")
                    for step in coach.upskilling_roadmap:
                        st.markdown(f"- {step}")
                with u2:
                    st.markdown("**Likely Interview Questions**")
                    for idx, q in enumerate(coach.interview_questions, start=1):
                        st.markdown(f"{idx}. {q}")
        return

    # ------------------------------------------------------------------
    # STATE A: CLEAN LANDING / UPLOAD INPUT VIEW
    # ------------------------------------------------------------------
    st.markdown(
        _clean_html(
            """
            <div style="text-align:center;padding:12px 0 22px 0;">
                <h1 style="font-size:2.15rem;font-weight:800;letter-spacing:-0.03em;color:#0f172a;margin-bottom:8px;">
                    Check your resume score &amp; job match
                </h1>
                <p style="font-size:1.02rem;color:#64748b;max-width:650px;margin:0 auto;">
                    Get an instant ATS compatibility check, keyword gap analysis, quantified impact review, and tailored interview preparation.
                </p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    col_res, col_jd = st.columns(2, gap="large")
    resume_text = ""
    resume_filename: str | None = None

    with col_res:
        with st.container(border=True):
            st.markdown("#### 1. Upload your resume")
            resume_source = st.segmented_control(
                "Resume Source",
                ["Upload PDF / DOCX", "Try Sample Resume", "Paste Text"],
                default="Upload PDF / DOCX",
                label_visibility="collapsed",
            )
            if resume_source == "Upload PDF / DOCX":
                uploaded = st.file_uploader(
                    "Drop your resume here (PDF, DOCX, or TXT)",
                    type=["pdf", "docx", "txt", "md"],
                )
                if uploaded is not None:
                    resume_filename = uploaded.name
                    try:
                        resume_text = extract_text_from_bytes(uploaded.read(), uploaded.name)
                        st.success(f"Loaded `{uploaded.name}` ({len(resume_text.split())} words).")
                    except Exception as exc:
                        st.error(f"Could not read file: {exc}")
            elif resume_source == "Try Sample Resume" and sample_resumes:
                chosen_res = st.selectbox("Choose a sample resume", list(sample_resumes.keys()))
                resume_filename = sample_resumes[chosen_res].name
                resume_text = sample_resumes[chosen_res].read_text(encoding="utf-8")
                with st.expander("Preview resume"):
                    st.text(resume_text[:1800])
            else:
                resume_text = st.text_area(
                    "Paste your resume text",
                    height=220,
                    placeholder="Paste your resume content here...",
                )

    with col_jd:
        with st.container(border=True):
            st.markdown("#### 2. Target job description")
            jd_source = st.segmented_control(
                "Job Source",
                ["Try Sample Job", "Paste Job Description"],
                default="Try Sample Job",
                label_visibility="collapsed",
            )
            if jd_source == "Try Sample Job" and sample_jds:
                chosen_jd = st.selectbox("Choose a sample job description", list(sample_jds.keys()))
                jd_title = chosen_jd
                jd_text = sample_jds[chosen_jd].read_text(encoding="utf-8")
                with st.expander("Preview job description"):
                    st.text(jd_text[:1800])
            else:
                jd_title = st.text_input("Job Title", placeholder="e.g. Senior Data Analyst")
                jd_text = st.text_area(
                    "Paste the job description here",
                    height=155,
                    placeholder="Paste responsibilities and required qualifications...",
                )

    btn_l, btn_c, btn_r = st.columns([1.2, 1.4, 1.2])
    with btn_c:
        if st.button("Analyze Resume →", type="primary", use_container_width=True):
            if not resume_text.strip() or not jd_text.strip():
                st.warning("Please provide both a resume and a job description to analyze.")
            else:
                with st.spinner("Scoring resume, checking ATS diagnostics, and matching skills..."):
                    _run_and_store_analysis(
                        repo,
                        resume_text,
                        jd_text,
                        jd_title or "Target Role",
                        resume_filename,
                        has_key,
                    )
                st.rerun()


def _render_market_insights(repo: DatabaseRepository) -> None:
    st.markdown("### Talent & Market Insights")
    summary = repo.get_summary_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Resumes Analyzed", summary.get("total_resumes", 0))
    k2.metric("Job Benchmarks", summary.get("total_evaluations", 0))
    k3.metric("Average Match Score", f"{summary.get('avg_score', 0.0)} / 100")
    k4.metric("Shortlist Rate", f"{summary.get('shortlist_rate', 0.0)}%")

    gap_df = repo.query_df("SELECT * FROM vw_skill_supply_demand_gap")
    rankings_df = repo.query_df("SELECT * FROM vw_candidate_role_rankings")
    cohort_df = repo.query_df("SELECT * FROM vw_experience_cohort_summary")

    f1, f2 = st.columns([1, 2])
    with f1:
        top_n = st.slider("Skills to display", min_value=5, max_value=25, value=12)
    with f2:
        roles_avail = ["All Roles"] + sorted(rankings_df["role_family"].dropna().unique().tolist())
        selected_role = st.selectbox("Filter by target role", roles_avail)

    filtered = rankings_df if selected_role == "All Roles" else rankings_df[rankings_df["role_family"] == selected_role]

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            if not gap_df.empty:
                st.plotly_chart(make_skill_gap_chart(gap_df, top_n=top_n), use_container_width=True)
    with c2:
        with st.container(border=True):
            if not filtered.empty:
                st.plotly_chart(make_score_distribution_chart(filtered), use_container_width=True)

    b1, b2 = st.columns([1, 1.3], gap="large")
    with b1:
        with st.container(border=True):
            st.markdown("#### Experience Cohort Summary")
            cohort_clean = cohort_df.rename(
                columns={
                    "experience_cohort": "Experience Band",
                    "unique_candidates": "Candidates",
                    "avg_overall_score": "Avg Score",
                    "avg_skill_coverage": "Avg Skill %",
                    "shortlist_rate_pct": "Shortlist %",
                }
            )[["Experience Band", "Candidates", "Avg Score", "Avg Skill %", "Shortlist %"]]
            st.dataframe(cohort_clean, use_container_width=True, hide_index=True)
    with b2:
        with st.container(border=True):
            if not filtered.empty:
                fig_scatter = px.scatter(
                    filtered,
                    x="years_experience",
                    y="overall_score",
                    color="role_family",
                    size="quantified_bullets_count",
                    hover_data=["candidate_name", "skill_coverage"],
                    title="Experience vs. Match Score (Size = Quantified Bullets)",
                    labels={"years_experience": "Experience (Years)", "overall_score": "Match Score", "role_family": "Role"},
                )
                fig_scatter.update_layout(
                    height=320,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=16, r=16, t=46, b=20),
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Candidate Leaderboard")
        board = filtered.rename(
            columns={
                "role_rank": "Rank",
                "candidate_name": "Candidate",
                "role_family": "Target Role",
                "years_experience": "Exp (Yrs)",
                "overall_score": "Score",
                "skill_coverage": "Skill Match %",
                "role_percentile": "Percentile",
            }
        )[["Rank", "Candidate", "Target Role", "Exp (Yrs)", "Score", "Skill Match %", "Percentile"]]
        st.dataframe(board, use_container_width=True, hide_index=True)


def _render_sql_studio(repo: DatabaseRepository) -> None:
    st.markdown("### SQL Analytics Studio")
    preset_name = st.selectbox("Select an analytical query template", list(PRESET_SQL_QUERIES.keys()))
    sql_input = st.text_area("Query Editor (Read-Only SELECT / WITH)", value=PRESET_SQL_QUERIES[preset_name], height=200)

    if st.button("Run Query", type="primary"):
        try:
            result_df = repo.run_readonly_query(sql_input)
            st.success(f"{len(result_df)} rows returned.")
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Export CSV",
                data=result_df.to_csv(index=False),
                file_name="resumeiq_sql_export.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Query Error: {exc}")


def _render_model_benchmarks(repo: DatabaseRepository) -> None:
    st.markdown("### Model Performance & Scoring Methodology")
    artifact = load_role_artifact()
    metrics = artifact["metrics"]

    k1, k2, k3 = st.columns(3)
    k1.metric("Role Classifier Accuracy (5-Fold CV)", f"{metrics['cv_accuracy']:.1%}")
    k2.metric("Macro F1 Score", f"{metrics['cv_macro_f1']:.1%}")
    k3.metric("Training Samples", metrics["n_samples"])

    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        with st.container(border=True):
            st.plotly_chart(
                make_confusion_matrix_chart(metrics["confusion_matrix"], ROLE_CLASSES),
                use_container_width=True,
            )
    with c2:
        with st.container(border=True):
            st.markdown("#### Scoring Weights")
            weights_df = pd.DataFrame(
                [{"Dimension": k.replace("_", " ").title(), "Weight": f"{v:.0%}"} for k, v in SCORE_WEIGHTS.items()]
            )
            st.dataframe(weights_df, use_container_width=True, hide_index=True)

            st.markdown("#### Top Predictive Keywords by Role")
            feat_df = pd.DataFrame(
                [{"Role": role, "Keywords": ", ".join(terms[:6])} for role, terms in metrics["top_features"].items()]
            )
            st.dataframe(feat_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_saas_css()
    _bootstrap_warehouse()
    repo = DatabaseRepository()
    has_key = bool(_sync_streamlit_secrets())

    render_top_navbar(has_ai_key=has_key)

    page = st.radio(
        "Navigation",
        ["Resume Checker", "Market Insights", "SQL Studio", "Model Benchmarks"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if page == "Resume Checker":
        _render_resume_checker(repo, has_key=has_key)
    elif page == "Market Insights":
        _render_market_insights(repo)
    elif page == "SQL Studio":
        _render_sql_studio(repo)
    else:
        _render_model_benchmarks(repo)


if __name__ == "__main__":
    main()
