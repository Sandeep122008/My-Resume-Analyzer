"""ResumeIQ — Production SaaS Resume Checker & Improvement Platform."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from app.components.ui_blocks import (
    _clean_html,
    ensure_analysis_diagnostics,
    inject_saas_css,
    render_diagnostic_feed_item,
    render_left_score_card,
    render_skill_pills,
    render_suggestion_row,
    render_top_navbar,
)
from data.seed_db import seed_database
from src.ai.coach import CoachingPlan, generate_ai_coaching, generate_offline_coaching
from src.config import GEMINI_API_KEY, SAMPLE_JDS_DIR, SAMPLE_RESUMES_DIR
from src.db.repository import DatabaseRepository
from src.ingestion.parser import extract_text_from_bytes
from src.ml.classifier import load_role_artifact
from src.ml.scorer import AnalysisResult, analyze_resume_against_jd
from src.nlp.extractor import estimate_jd_min_experience, extract_jd_skills

st.set_page_config(
    page_title="ResumeIQ — Instant Resume Score & ATS Optimization",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def _bootstrap_runtime() -> bool:
    repo = DatabaseRepository()
    if not repo.db_path.exists():
        seed_database(reset=True)
    else:
        repo.init_db()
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


def _persist_scan(
    repo: DatabaseRepository,
    analysis: AnalysisResult,
    jd_text: str,
    jd_title: str,
) -> None:
    try:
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
    except Exception:
        pass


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
- **Skill Match:** {analysis.skill_coverage:.0f}%
- **Experience Fit:** {analysis.experience_score:.0f}% ({analysis.years_experience} yrs vs {analysis.jd_min_experience} yrs target)
- **Quantified Impact:** {analysis.impact_score:.0f}% ({analysis.quantified_bullets_count} quantified bullets)
- **Sections Completeness:** {sections_score:.0f}%

## Skills Audit
- **Matched Skills:** {', '.join(analysis.matched_skills) or 'None'}
- **Missing Required Skills:** {', '.join(analysis.missing_required_skills) or 'None'}
- **Missing Preferred Skills:** {', '.join(analysis.missing_preferred_skills) or 'None'}

## Summary & Priority Suggestions
{coach.executive_summary}

### Bullet Point Rewrites
{bullets_md}

### Targeted Interview Questions
{questions_md}
"""


def _run_analysis(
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
        use_gemini_embeddings=False,
    )
    coach = generate_ai_coaching(analysis, jd_text) if has_key else generate_offline_coaching(analysis)
    _persist_scan(repo, analysis, jd_text, jd_title)
    st.session_state["active_analysis"] = analysis
    st.session_state["active_coach"] = coach
    st.session_state["active_job_title"] = jd_title
    st.session_state["active_resume_text"] = resume_text
    st.session_state["active_jd_text"] = jd_text


def _render_results_view(repo: DatabaseRepository, has_key: bool) -> None:
    analysis: AnalysisResult = st.session_state["active_analysis"]
    coach: CoachingPlan = st.session_state["active_coach"]
    job_title: str = st.session_state.get("active_job_title", "Target Role")
    diag, content_score, sections_score = ensure_analysis_diagnostics(analysis)

    if st.button("← Check another resume", type="secondary"):
        for key in ["active_analysis", "active_coach", "active_job_title", "active_resume_text", "active_jd_text"]:
            st.session_state.pop(key, None)
        st.rerun()

    left_col, right_col = st.columns([1.02, 2.18], gap="large")

    with left_col:
        render_left_score_card(analysis)
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        report_md = _build_markdown_report(analysis, coach, job_title)
        st.download_button(
            label="Download Report (.md)",
            data=report_md,
            file_name=f"resume_report_{analysis.parsed_resume.candidate_name.lower().replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with right_col:
        tab_match, tab_content, tab_suggestions, tab_sections, tab_prep = st.tabs(
            ["🎯 Job Match", "📄 Content", "✨ Suggestions", "📑 Sections", "💬 Interview Prep"]
        )

        # 1. JOB MATCH TAB
        with tab_match:
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#eff6ff;color:#2563eb;">🎯</span>
                                <span>Job Match</span>
                            </div>
                            <span style="font-weight:700;color:#2563eb;font-size:0.95rem;">{analysis.skill_coverage:.0f}%</span>
                        </div>
                        <div class="saas-progress-track">
                            <div class="saas-progress-fill" style="width:{min(100, int(analysis.skill_coverage))}%;background:#2563eb;"></div>
                        </div>
                        <div style="font-size:0.9rem;color:#475569;margin-bottom:10px;">
                            Targeting <strong>{html.escape(job_title)}</strong> — {html.escape(coach.executive_summary)}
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

                with st.expander("Update job description & re-check match"):
                    new_title = st.text_input("Job Title", value=job_title, key="rematch_title")
                    new_jd = st.text_area(
                        "Paste the job description here",
                        value=st.session_state.get("active_jd_text", ""),
                        height=150,
                        key="rematch_jd",
                    )
                    if st.button("See Job Match", type="primary", key="rematch_btn"):
                        if new_jd.strip():
                            with st.spinner("Updating job match..."):
                                _run_analysis(
                                    repo,
                                    st.session_state["active_resume_text"],
                                    new_jd,
                                    new_title or "Target Role",
                                    analysis.parsed_resume.source_filename,
                                    has_key,
                                )
                            st.rerun()

        # 2. CONTENT DIAGNOSTICS TAB
        bar_color = "#10b981" if content_score >= 75 else ("#f59e0b" if content_score >= 55 else "#ef4444")

        readability_row = render_diagnostic_feed_item(
            "✅" if diag.readability_issues == 0 else "⚠️",
            "ATS Readability",
            (
                "Standard section headers, contact details, and clean structure detected — easy for ATS parsers to read."
                if diag.readability_issues == 0
                else "Missing contact email or standard section headings. Add clear headers like Summary, Skills, Experience, and Education."
            ),
            "Keep a clean single-column layout without tables or floating text boxes.",
        )
        exp_row = render_diagnostic_feed_item(
            "✅" if analysis.experience_score >= 80 else "⚠️",
            "Experience Detail",
            f"Detected ~{analysis.years_experience:.1f} years of relevant experience against {analysis.jd_min_experience:.1f}+ years target ({analysis.jd_seniority}).",
            "Highlight your most relevant project and work metrics near the top of your Experience section.",
        )
        quant_row = render_diagnostic_feed_item(
            "✅" if (diag.unquantified_bullets == 0 and analysis.bullet_audits) else "❗",
            "Quantify Impact",
            (
                f"All {len(analysis.bullet_audits)} bullet points include measurable impact."
                if (diag.unquantified_bullets == 0 and analysis.bullet_audits)
                else f"{diag.unquantified_bullets} of {len(analysis.bullet_audits)} bullets lack measurable outcomes (%, $, time saved, or scale)."
            ),
            "Follow Action Verb + Task + Measurable Result (e.g., 'Reduced query latency by 42% across 1.2M rows').",
        )
        rep_detail = (
            "No overused starting verbs detected across your bullet points."
            if not diag.repeated_verbs
            else f"Repeated opening verbs detected: {', '.join(f'{v} ({c}x)' for v, c in diag.repeated_verbs.items())}."
        )
        rep_row = render_diagnostic_feed_item(
            "✅" if diag.repetition_issues == 0 else "⚠️",
            "Repetition",
            rep_detail,
            "Vary strong opening verbs such as Architected, Automated, Engineered, Forecasted, Optimized.",
        )
        len_row = render_diagnostic_feed_item(
            "✅" if not diag.length_issue else "⚠️",
            "Length",
            f"Word count is {analysis.parsed_resume.word_count} words ({'ideal 1–2 page ATS range' if not diag.length_issue else 'outside the ideal 250–1,000 word range'}).",
        )
        cons_row = render_diagnostic_feed_item(
            "✅" if diag.bullet_consistency_issues == 0 else "⚠️",
            "Bullets Consistency",
            (
                "Bullet points follow a consistent, action-oriented structure."
                if diag.bullet_consistency_issues == 0
                else f"{diag.bullet_consistency_issues} bullets could start with stronger action verbs or more consistent length."
            ),
        )

        with tab_content:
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
                with st.expander("Inspect all resume bullets"):
                    if analysis.bullet_audits:
                        audit_df = pd.DataFrame(
                            [
                                {
                                    "Quantified": "Yes" if b.has_quantified_impact else "Missing",
                                    "Action Verb": "Yes" if b.has_action_verb else "Weak",
                                    "Metrics Found": ", ".join(b.matched_metrics) or "—",
                                    "Bullet": b.text,
                                }
                                for b in analysis.bullet_audits
                            ]
                        )
                        st.dataframe(audit_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No bulleted lines were found. Use '-' or '•' bullets in Experience and Projects.")

        # 3. ACTIONABLE SUGGESTIONS & BULLET REWRITES TAB
        with tab_suggestions:
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        """
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#eff6ff;color:#2563eb;">✨</span>
                                <span>Suggestions &amp; Bullet Rewrites</span>
                            </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                suggestion_items: list[str] = []
                for idx, rec in enumerate(analysis.recommendations):
                    suggestion_items.append(
                        render_suggestion_row(rec, tag="High Impact" if idx == 0 else "Quick Win", quick=(idx > 0))
                    )
                for gap in coach.critical_gaps[:2]:
                    if gap not in analysis.recommendations:
                        suggestion_items.append(render_suggestion_row(gap, tag="Recommended", quick=False))

                st.markdown("".join(suggestion_items), unsafe_allow_html=True)

                st.markdown("**Suggested Bullet Improvements**")
                for idx, rw in enumerate(coach.bullet_rewrites, start=1):
                    st.markdown(
                        _clean_html(
                            f"""
                            <div class="rewrite-card">
                                <div class="rewrite-before"><strong>Original #{idx}:</strong> {html.escape(rw.original)}</div>
                                <div class="rewrite-after"><strong>Improved:</strong> {html.escape(rw.improved)}</div>
                                <div class="rewrite-why">{html.escape(rw.rationale)}</div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )

        # 4. SECTIONS CHECKLIST TAB
        sec_color = "#10b981" if sections_score >= 80 else "#f59e0b"
        section_items = [
            ("Summary", "summary" in analysis.parsed_resume.sections, "Concise pitch aligned to target role"),
            ("Skills", "skills" in analysis.parsed_resume.sections, "Grouped technical keywords for ATS"),
            ("Experience", "experience" in analysis.parsed_resume.sections, "Role history with measurable outcomes"),
            ("Education", "education" in analysis.parsed_resume.sections, f"Detected: {analysis.parsed_resume.education_level}"),
            ("Projects", "projects" in analysis.parsed_resume.sections, "Hands-on portfolio proof points"),
        ]
        section_cards_html = "".join(
            f'<div class="section-box">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">'
            f'<strong style="font-size:0.9rem;color:#0f172a;">{name}</strong>'
            f'<span class="{"pill-ok" if ok else "pill-warn"}">{"Detected" if ok else "Missing"}</span>'
            f'</div>'
            f'<div style="font-size:0.8rem;color:#64748b;">{html.escape(hint)}</div>'
            f'</div>'
            for name, ok, hint in section_items
        )
        with tab_sections:
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#ecfdf5;color:#059669;">📑</span>
                                <span>Sections</span>
                            </div>
                            <span style="font-weight:700;color:{sec_color};font-size:0.95rem;">{sections_score:.0f}%</span>
                        </div>
                        <div class="saas-progress-track">
                            <div class="saas-progress-fill" style="width:{min(100, int(sections_score))}%;background:{sec_color};"></div>
                        </div>
                        <div class="section-grid">{section_cards_html}</div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

        # 5. INTERVIEW PREP & UPSKILLING ROADMAP TAB
        with tab_prep:
            with st.container(border=True):
                st.markdown(
                    _clean_html(
                        """
                        <div class="saas-card-header">
                            <div class="saas-card-title">
                                <span class="saas-icon-circle" style="background:#eef2ff;color:#4f46e5;">💬</span>
                                <span>Next Steps &amp; Interview Prep</span>
                            </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown("**Skill-Building Actions**")
                    for step in coach.upskilling_roadmap:
                        st.markdown(f"- {step}")
                with c2:
                    st.markdown("**Likely Interview Questions**")
                    for idx, q in enumerate(coach.interview_questions, start=1):
                        st.markdown(f"{idx}. {q}")


def _render_landing_view(repo: DatabaseRepository, has_key: bool) -> None:
    sample_resumes = _load_sample_files(SAMPLE_RESUMES_DIR)
    sample_jds = _load_sample_files(SAMPLE_JDS_DIR)

    st.markdown(
        _clean_html(
            """
            <div style="text-align:center;padding:10px 0 24px 0;">
                <h1 style="font-size:2.2rem;font-weight:800;letter-spacing:-0.03em;color:#0f172a;margin-bottom:8px;">
                    Check your resume score &amp; job match
                </h1>
                <p style="font-size:1.02rem;color:#64748b;max-width:640px;margin:0 auto;">
                    Upload your resume and target job description to get an instant ATS score, skill gap breakdown, and tailored rewrite suggestions.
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
            st.markdown("#### 1. Your Resume")
            resume_source = st.segmented_control(
                "Resume Source",
                ["Upload PDF / DOCX", "Sample Resume", "Paste Text"],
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
            elif resume_source == "Sample Resume" and sample_resumes:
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
            st.markdown("#### 2. Target Job Description")
            jd_source = st.segmented_control(
                "Job Source",
                ["Paste Job Description", "Sample Job"],
                default="Paste Job Description",
                label_visibility="collapsed",
            )
            if jd_source == "Sample Job" and sample_jds:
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

    _, btn_col, _ = st.columns([1.2, 1.4, 1.2])
    with btn_col:
        if st.button("Analyze Resume →", type="primary", use_container_width=True):
            if not resume_text.strip() or not jd_text.strip():
                st.warning("Please provide both a resume and a job description.")
            else:
                with st.spinner("Scoring resume, checking ATS diagnostics, and building suggestions..."):
                    _run_analysis(
                        repo,
                        resume_text,
                        jd_text,
                        jd_title or "Target Role",
                        resume_filename,
                        has_key,
                    )
                st.rerun()


def main() -> None:
    inject_saas_css()
    _bootstrap_runtime()
    repo = DatabaseRepository()
    has_key = bool(_sync_streamlit_secrets())

    active: AnalysisResult | None = st.session_state.get("active_analysis")
    render_top_navbar(
        candidate_name=active.parsed_resume.candidate_name if active else None,
        predicted_role=active.role_prediction.predicted_role if active else None,
        has_ai_key=has_key,
    )

    if active is not None:
        _render_results_view(repo, has_key=has_key)
    else:
        _render_landing_view(repo, has_key=has_key)


if __name__ == "__main__":
    main()
