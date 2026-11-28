"""Streamlit Web Application & BI Dashboard for Resume Analyzer."""

from __future__ import annotations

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
    make_gauge_chart,
    make_radar_chart,
    make_role_prob_chart,
    make_score_distribution_chart,
    make_skill_gap_chart,
)
from data.seed_db import seed_database
from src.ai.coach import CoachingPlan, generate_ai_coaching, generate_offline_coaching
from src.config import GEMINI_API_KEY, GEMINI_MODEL, SAMPLE_JDS_DIR, SAMPLE_RESUMES_DIR, SCORE_WEIGHTS
from src.db.repository import DatabaseRepository
from src.ingestion.parser import extract_text_from_bytes
from src.ml.classifier import ROLE_CLASSES, load_role_artifact
from src.ml.scorer import AnalysisResult, analyze_resume_against_jd
from src.nlp.extractor import estimate_jd_min_experience, extract_jd_skills

st.set_page_config(
    page_title="Resume Analyzer & Talent Intelligence",
    page_icon="🎯",
    layout="wide",
)

PRESET_SQL_QUERIES: dict[str, str] = {
    "1. Candidate Role Rankings (Window Functions)": """SELECT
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
    "2. Skill Supply vs. Demand Gap (CTEs)": """SELECT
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
    "3. Experience Cohort Shortlist Rates": """SELECT
    experience_cohort,
    evaluation_count,
    unique_candidates,
    avg_overall_score,
    avg_skill_coverage,
    avg_quantified_bullets,
    shortlist_rate_pct
FROM vw_experience_cohort_summary;""",
    "4. Role Benchmark KPIs": """SELECT * FROM vw_role_benchmark_kpis;""",
    "5. High-Impact Candidates Missing Top Required Skills": """WITH candidate_best AS (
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
    """Sync Streamlit Cloud Secrets into environment variables when available."""
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"]).strip()
        if "GEMINI_MODEL" in st.secrets and str(st.secrets["GEMINI_MODEL"]).strip():
            os.environ["GEMINI_MODEL"] = str(st.secrets["GEMINI_MODEL"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()


def _ensure_initialized(repo: DatabaseRepository) -> None:
    _bootstrap_warehouse()
    if not repo.db_path.exists():
        seed_database(reset=True)


def _load_sample_files(folder: Path) -> dict[str, Path]:
    if not folder.exists():
        return {}
    return {p.stem.replace("_", " ").title(): p for p in sorted(folder.glob("*.txt"))}


def _build_markdown_report(analysis: AnalysisResult, coach: CoachingPlan, job_title: str) -> str:
    bullets_md = "\n".join(
        f"- **Original:** {b.original}\n  - **Improved:** {b.improved}\n  - **Why:** {b.rationale}"
        for b in coach.bullet_rewrites
    )
    questions_md = "\n".join(f"{idx}. {q}" for idx, q in enumerate(coach.interview_questions, start=1))
    return f"""# Resume Analysis Report — {analysis.parsed_resume.candidate_name}

**Target Role:** {job_title}
**Predicted Role Family:** {analysis.role_prediction.predicted_role} ({analysis.role_prediction.confidence:.1%})
**Overall ATS & Fit Score:** {analysis.overall_score:.1f} / 100 ({'Shortlist Ready' if analysis.shortlist_flag else 'Needs Tailoring'})

## Score Breakdown
- **Semantic Similarity ({analysis.similarity.embedding_method}):** {analysis.similarity.semantic_similarity:.1f}/100
- **TF-IDF Lexical Baseline:** {analysis.similarity.tfidf_similarity:.1f}/100
- **Skill Coverage:** {analysis.skill_coverage:.1f}/100
- **Experience Fit:** {analysis.experience_score:.1f}/100 ({analysis.years_experience} yrs vs {analysis.jd_min_experience} yrs JD)
- **Quantified Impact:** {analysis.impact_score:.1f}/100 ({analysis.quantified_bullets_count} quantified bullets)
- **ATS Completeness:** {analysis.ats_completeness:.1f}/100

## Skills Audit
- **Matched Skills:** {', '.join(analysis.matched_skills) or 'None'}
- **Missing Required Skills:** {', '.join(analysis.missing_required_skills) or 'None'}
- **Missing Preferred Skills:** {', '.join(analysis.missing_preferred_skills) or 'None'}

## AI Career Coach Summary ({coach.provider})
{coach.executive_summary}

### Bullet Point Rewrites
{bullets_md}

### Targeted Interview Prep Questions
{questions_md}
"""


def main() -> None:
    repo = DatabaseRepository()
    _ensure_initialized(repo)

    st.title("🎯 Resume Analyzer & Talent Intelligence Platform")
    st.caption(
        "Showcasing **Python ETL**, **SQL Analytics (CTEs & Window Functions)**, "
        "**Machine Learning & Embeddings**, **Data Science Evaluation**, and **BI Analytics**."
    )

    with st.sidebar:
        st.header("⚙️ Configuration & Warehouse")
        summary = repo.get_summary_counts()
        col_a, col_b = st.columns(2)
        col_a.metric("Resumes", summary.get("total_resumes", 0))
        col_b.metric("Evaluations", summary.get("total_evaluations", 0))
        col_c, col_d = st.columns(2)
        col_c.metric("Avg Score", f"{summary.get('avg_score', 0.0)}")
        col_d.metric("Shortlist %", f"{summary.get('shortlist_rate', 0.0)}%")

        st.divider()
        active_key = _sync_streamlit_secrets()
        has_key = bool(active_key)
        active_model = os.getenv("GEMINI_MODEL", GEMINI_MODEL)
        if has_key:
            st.success(f"Mode: **Hybrid (Local ML + Gemini `{active_model}`)**")
        else:
            st.info("Mode: **100% Free Local ML & SQL** (`local-lsa-tfidf` + `offline-rule-engine`)")
        use_gemini_embed = st.toggle(
            "Use Gemini Embeddings (gemini-embedding-001)",
            value=False,
            disabled=not has_key,
            help="Optional: uses Gemini API embeddings if configured; local LSA+TF-IDF runs 100% free offline.",
        )
        use_gemini_coach = st.toggle(
            f"Use Gemini AI Coach ({active_model})",
            value=has_key,
            disabled=not has_key,
            help="Optional: generates structured JSON bullet rewrites via Gemini; offline coach runs 100% free.",
        )

        st.divider()
        if st.button("🔄 Reset & Re-seed Demo Data", use_container_width=True):
            with st.spinner("Re-seeding SQLite warehouse..."):
                stats = seed_database(reset=True)
            st.success(f"Seeded {stats['resumes']} resumes, {stats['jobs']} JDs, {stats['evaluations']} evaluations.")
            st.rerun()

    tab_analyze, tab_bi, tab_sql, tab_ds = st.tabs(
        [
            "🎯 Resume Analyzer",
            "📊 Talent & Market Analytics",
            "🗄️ Live SQL Explorer",
            "🧪 ML & Data Science Benchmarks",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: CANDIDATE RESUME ANALYZER
    # ------------------------------------------------------------------
    with tab_analyze:
        sample_resumes = _load_sample_files(SAMPLE_RESUMES_DIR)
        sample_jds = _load_sample_files(SAMPLE_JDS_DIR)

        left_col, right_col = st.columns(2)
        resume_text = ""
        resume_filename: str | None = None

        with left_col:
            st.subheader("1. Candidate Resume")
            resume_mode = st.radio(
                "Resume Input Source",
                ["Sample Resume", "Upload File (PDF / DOCX / TXT)", "Paste Resume Text"],
                horizontal=True,
            )
            if resume_mode == "Sample Resume" and sample_resumes:
                chosen_res = st.selectbox("Select sample resume", list(sample_resumes.keys()))
                resume_filename = sample_resumes[chosen_res].name
                resume_text = sample_resumes[chosen_res].read_text(encoding="utf-8")
                with st.expander("Preview selected resume"):
                    st.text(resume_text[:2500])
            elif resume_mode == "Upload File (PDF / DOCX / TXT)":
                uploaded = st.file_uploader("Upload resume", type=["pdf", "docx", "txt", "md"])
                if uploaded is not None:
                    resume_filename = uploaded.name
                    try:
                        resume_text = extract_text_from_bytes(uploaded.read(), uploaded.name)
                        st.success(f"Extracted {len(resume_text.split())} words from `{uploaded.name}`.")
                    except Exception as exc:
                        st.error(f"Could not parse file: {exc}")
            else:
                resume_text = st.text_area("Paste raw resume text", height=240, placeholder="Paste resume content here...")

        with right_col:
            st.subheader("2. Target Job Description")
            jd_mode = st.radio(
                "Job Description Source",
                ["Sample JD", "Paste Custom JD"],
                horizontal=True,
            )
            jd_title = "Custom Target Role"
            jd_company = "Target Company"
            if jd_mode == "Sample JD" and sample_jds:
                chosen_jd = st.selectbox("Select sample JD", list(sample_jds.keys()))
                jd_title = chosen_jd
                jd_text = sample_jds[chosen_jd].read_text(encoding="utf-8")
                with st.expander("Preview selected job description"):
                    st.text(jd_text[:2500])
            else:
                jd_title = st.text_input("Job Title", value="Data Scientist / Data Analyst")
                jd_company = st.text_input("Company", value="Target Company")
                jd_text = st.text_area("Paste Job Description", height=180, placeholder="Paste target JD here...")

        save_to_sql = st.checkbox("Persist this scan into SQL warehouse for BI analytics", value=True)

        if st.button("🚀 Run Full Python + NLP + ML + AI Analysis", type="primary", use_container_width=True):
            if not resume_text.strip() or not jd_text.strip():
                st.warning("Please provide both a Resume and a Job Description.")
            else:
                with st.spinner("Running ingestion, skill extraction, ML classification, scoring, and AI coaching..."):
                    analysis = analyze_resume_against_jd(
                        resume_text,
                        jd_text,
                        filename=resume_filename,
                        use_gemini_embeddings=use_gemini_embed,
                    )
                    coach = (
                        generate_ai_coaching(analysis, jd_text)
                        if use_gemini_coach
                        else generate_offline_coaching(analysis)
                    )
                    if save_to_sql:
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
                            title=jd_title,
                            company=jd_company,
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
                    st.session_state["last_analysis"] = analysis
                    st.session_state["last_coach"] = coach
                    st.session_state["last_job_title"] = jd_title

        if "last_analysis" in st.session_state:
            analysis: AnalysisResult = st.session_state["last_analysis"]
            coach: CoachingPlan = st.session_state["last_coach"]
            job_label: str = st.session_state["last_job_title"]

            st.divider()
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Overall Fit Score", f"{analysis.overall_score:.1f}/100")
            m2.metric("Verdict", "Shortlist Ready" if analysis.shortlist_flag else "Needs Tailoring")
            m3.metric(
                "Predicted Role",
                analysis.role_prediction.predicted_role,
                f"{analysis.role_prediction.confidence:.0%} conf.",
            )
            m4.metric("Experience", f"{analysis.years_experience} yrs", f"JD min: {analysis.jd_min_experience} yrs")
            m5.metric(
                "Quantified Bullets",
                f"{analysis.quantified_bullets_count}/{len(analysis.bullet_audits)}",
                f"Impact: {analysis.impact_score:.0f}/100",
            )

            c1, c2, c3 = st.columns([1, 1.1, 1.1])
            with c1:
                st.plotly_chart(make_gauge_chart(analysis.overall_score), use_container_width=True)
                st.caption(
                    f"TF-IDF Baseline: **{analysis.similarity.tfidf_similarity:.1f}** | "
                    f"Semantic ({analysis.similarity.embedding_method}): **{analysis.similarity.semantic_similarity:.1f}**"
                )
            with c2:
                st.plotly_chart(make_radar_chart(analysis), use_container_width=True)
            with c3:
                st.plotly_chart(
                    make_role_prob_chart(analysis.role_prediction.probabilities),
                    use_container_width=True,
                )

            st.subheader("🧩 Skill Coverage & Gap Matrix")
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(f"**✅ Matched ({len(analysis.matched_skills)})**")
                st.write(", ".join(analysis.matched_skills) or "None")
            with s2:
                st.markdown(f"**🚨 Missing Required ({len(analysis.missing_required_skills)})**")
                st.write(", ".join(analysis.missing_required_skills) or "None")
            with s3:
                st.markdown(f"**⚠️ Missing Preferred ({len(analysis.missing_preferred_skills)})**")
                st.write(", ".join(analysis.missing_preferred_skills) or "None")
            with s4:
                st.markdown(f"**➕ Additional Candidate Skills ({len(analysis.extra_resume_skills)})**")
                st.write(", ".join(analysis.extra_resume_skills) or "None")

            with st.expander("🔍 Quantified Impact Bullet Audit", expanded=False):
                if analysis.bullet_audits:
                    audit_df = pd.DataFrame(
                        [
                            {
                                "Quantified": "✅" if b.has_quantified_impact else "❌",
                                "Action Verb": "✅" if b.has_action_verb else "❌",
                                "Metrics Found": ", ".join(b.matched_metrics) or "—",
                                "Bullet Text": b.text,
                            }
                            for b in analysis.bullet_audits
                        ]
                    )
                    st.dataframe(audit_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No bulleted lines detected. Use '-' or '•' bullets in Experience/Projects.")

            st.subheader(f"🤖 AI Career Coach & Rewrite Plan (`{coach.provider}`)")
            st.write(coach.executive_summary)
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Top Strengths**")
                for item in coach.strengths:
                    st.markdown(f"- {item}")
            with g2:
                st.markdown("**Priority Gaps to Close**")
                for item in coach.critical_gaps:
                    st.markdown(f"- {item}")

            st.markdown("**Before → After Bullet Point Rewrites**")
            for idx, rw in enumerate(coach.bullet_rewrites, start=1):
                with st.container(border=True):
                    st.markdown(f"**#{idx} Original:** {rw.original}")
                    st.markdown(f"**Improved:** {rw.improved}")
                    st.caption(f"Rationale: {rw.rationale}")

            u1, u2 = st.columns(2)
            with u1:
                st.markdown("**Upskilling & Portfolio Actions**")
                for step in coach.upskilling_roadmap:
                    st.markdown(f"- {step}")
            with u2:
                st.markdown("**Likely Interview Questions**")
                for idx, q in enumerate(coach.interview_questions, start=1):
                    st.markdown(f"{idx}. {q}")

            report_md = _build_markdown_report(analysis, coach, job_label)
            st.download_button(
                label="📥 Download Full Analysis Report (.md)",
                data=report_md,
                file_name=f"resume_report_{analysis.parsed_resume.candidate_name.lower().replace(' ', '_')}.md",
                mime="text/markdown",
            )

    # ------------------------------------------------------------------
    # TAB 2: TALENT & MARKET ANALYTICS (DATA ANALYST BI VIEW)
    # ------------------------------------------------------------------
    with tab_bi:
        st.subheader("📊 SQL-Powered Talent & Market Intelligence")
        gap_df = repo.query_df("SELECT * FROM vw_skill_supply_demand_gap")
        rankings_df = repo.query_df("SELECT * FROM vw_candidate_role_rankings")
        cohort_df = repo.query_df("SELECT * FROM vw_experience_cohort_summary")
        role_kpis_df = repo.query_df("SELECT * FROM vw_role_benchmark_kpis")

        f1, f2 = st.columns([1, 2])
        with f1:
            top_n_skills = st.slider("Top N Gap Skills to Display", min_value=5, max_value=25, value=15)
        with f2:
            roles_avail = ["All Roles"] + sorted(rankings_df["role_family"].dropna().unique().tolist())
            selected_role = st.selectbox("Filter Leaderboard & Distribution by Role Family", roles_avail)

        filtered_rankings = (
            rankings_df
            if selected_role == "All Roles"
            else rankings_df[rankings_df["role_family"] == selected_role]
        )

        col_l, col_r = st.columns(2)
        with col_l:
            if not gap_df.empty:
                st.plotly_chart(make_skill_gap_chart(gap_df, top_n=top_n_skills), use_container_width=True)
        with col_r:
            if not filtered_rankings.empty:
                st.plotly_chart(make_score_distribution_chart(filtered_rankings), use_container_width=True)

        st.markdown("### Role Family Benchmark KPIs (`vw_role_benchmark_kpis`)")
        st.dataframe(role_kpis_df, use_container_width=True, hide_index=True)

        c_left, c_right = st.columns([1, 1.3])
        with c_left:
            st.markdown("### Experience Cohort Performance (`vw_experience_cohort_summary`)")
            st.dataframe(cohort_df, use_container_width=True, hide_index=True)
        with c_right:
            if not filtered_rankings.empty:
                fig_scatter = px.scatter(
                    filtered_rankings,
                    x="years_experience",
                    y="overall_score",
                    color="role_family",
                    size="quantified_bullets_count",
                    hover_data=["candidate_name", "skill_coverage"],
                    title="Experience vs. Fit Score (Bubble Size = Quantified Bullets)",
                )
                fig_scatter.update_layout(height=340, margin=dict(l=15, r=15, t=45, b=20))
                st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("### Candidate Role Leaderboard (`DENSE_RANK()` & `PERCENT_RANK()`)")
        st.dataframe(filtered_rankings, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: LIVE SQL EXPLORER
    # ------------------------------------------------------------------
    with tab_sql:
        st.subheader("🗄️ Live Read-Only SQL Explorer")
        st.caption(
            "Run CTEs, Window Functions, and analytical joins directly against the live SQLite database (`data/resume_analyzer.db`)."
        )
        preset_name = st.selectbox("Choose a showcase analytical query", list(PRESET_SQL_QUERIES.keys()))
        sql_input = st.text_area("SQL Query (SELECT / WITH only)", value=PRESET_SQL_QUERIES[preset_name], height=210)

        if st.button("▶️ Execute SQL Query", type="primary"):
            try:
                result_df = repo.run_readonly_query(sql_input)
                st.success(f"Returned {len(result_df)} rows × {len(result_df.columns)} columns.")
                st.dataframe(result_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "📥 Export Query Result (CSV)",
                    data=result_df.to_csv(index=False),
                    file_name="sql_query_export.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"SQL Error: {exc}")

    # ------------------------------------------------------------------
    # TAB 4: MODEL & DATA SCIENCE BENCHMARKS
    # ------------------------------------------------------------------
    with tab_ds:
        st.subheader("🧪 ML Model Evaluation & Data Science Benchmarks")
        artifact = load_role_artifact()
        metrics = artifact["metrics"]

        k1, k2, k3 = st.columns(3)
        k1.metric("Role Classifier 5-Fold CV Accuracy", f"{metrics['cv_accuracy']:.1%}")
        k2.metric("5-Fold CV Macro F1", f"{metrics['cv_macro_f1']:.1%}")
        k3.metric("Curated Training Corpus Samples", metrics["n_samples"])

        b_left, b_right = st.columns([1.15, 1])
        with b_left:
            st.plotly_chart(
                make_confusion_matrix_chart(metrics["confusion_matrix"], ROLE_CLASSES),
                use_container_width=True,
            )
        with b_right:
            st.markdown("#### Composite Fit Scoring Weights")
            weights_df = pd.DataFrame(
                [
                    {"Feature Dimension": k.replace("_", " ").title(), "Weight": f"{v:.0%}"}
                    for k, v in SCORE_WEIGHTS.items()
                ]
            )
            st.dataframe(weights_df, use_container_width=True, hide_index=True)

            st.markdown("#### Top Predictive TF-IDF Terms per Role")
            feat_df = pd.DataFrame(
                [
                    {"Role": role, "Top Predictive Keywords": ", ".join(terms)}
                    for role, terms in metrics["top_features"].items()
                ]
            )
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        evals_df = repo.query_df(
            "SELECT overall_score, tfidf_similarity, semantic_similarity, skill_coverage, experience_score, impact_score, shortlist_flag FROM evaluations"
        )
        if not evals_df.empty:
            st.markdown("#### TF-IDF Baseline vs. Semantic Similarity Correlation")
            d1, d2 = st.columns(2)
            with d1:
                fig_cmp = px.scatter(
                    evals_df,
                    x="tfidf_similarity",
                    y="semantic_similarity",
                    color=evals_df["shortlist_flag"].map({1: "Shortlisted", 0: "Below Threshold"}),
                    title="Lexical TF-IDF vs. Semantic Similarity",
                    labels={"color": "Outcome"},
                )
                st.plotly_chart(fig_cmp, use_container_width=True)
            with d2:
                corr = evals_df.corr(numeric_only=True).round(3)
                fig_corr = px.imshow(
                    corr,
                    text_auto=True,
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Feature Correlation Matrix (Evaluations Table)",
                )
                st.plotly_chart(fig_corr, use_container_width=True)


if __name__ == "__main__":
    main()
