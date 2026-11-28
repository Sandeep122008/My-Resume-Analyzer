"""Production SaaS HTML/CSS UI components for ResumeIQ."""

from __future__ import annotations

import html
import math

import streamlit as st

from src.ml.scorer import AnalysisResult
from src.nlp.extractor import ContentDiagnostics, audit_bullets, compute_content_diagnostics


def _clean_html(raw: str) -> str:
    """Strip leading whitespace per line so Streamlit Markdown never renders HTML as code blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def inject_saas_css() -> None:
    """Apply clean SaaS styling and hide Streamlit developer chrome."""
    st.markdown(
        _clean_html(
            """
            <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }

            .stApp {
                background-color: #f8fafc;
                color: #0f172a;
            }
            #MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"],
            [data-testid="stDecoration"], [data-testid="stToolbar"] {
                display: none !important;
            }
            header[data-testid="stHeader"] {
                background: transparent !important;
                height: 0.4rem !important;
            }
            .block-container {
                max-width: 1180px !important;
                padding-top: 1rem !important;
                padding-bottom: 3rem !important;
                padding-left: 1.5rem !important;
                padding-right: 1.5rem !important;
            }

            /* Minimal Clean Top Header */
            .saas-navbar {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 16px;
                padding: 13px 22px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
                margin-bottom: 20px;
            }
            .saas-brand {
                display: flex;
                align-items: center;
                gap: 10px;
                font-weight: 800;
                font-size: 1.18rem;
                color: #0f172a;
                letter-spacing: -0.02em;
            }
            .saas-logo-dot {
                width: 32px;
                height: 32px;
                border-radius: 10px;
                background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
                color: #ffffff;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                font-size: 0.95rem;
                font-weight: 800;
            }
            .saas-nav-meta {
                display: flex;
                align-items: center;
                gap: 10px;
                font-size: 0.85rem;
                color: #475569;
                font-weight: 500;
            }
            .saas-status-pill {
                background: #eff6ff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
                border-radius: 999px;
                padding: 4px 12px;
                font-size: 0.78rem;
                font-weight: 600;
            }

            /* Cards */
            .saas-card-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 12px;
            }
            .saas-card-title {
                font-size: 1.06rem;
                font-weight: 700;
                color: #0f172a;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            .saas-icon-circle {
                width: 34px;
                height: 34px;
                border-radius: 10px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                font-size: 1rem;
                background: #f1f5f9;
            }
            .saas-progress-track {
                width: 100%;
                height: 5px;
                border-radius: 999px;
                background: #e2e8f0;
                overflow: hidden;
                margin-bottom: 16px;
            }
            .saas-progress-fill {
                height: 100%;
                border-radius: 999px;
            }

            /* Left Score Panel */
            .score-panel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 20px;
                overflow: hidden;
                box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
            }
            .score-panel-hero {
                padding: 24px 20px 18px 20px;
                text-align: center;
                border-bottom: 1px solid #f1f5f9;
            }
            .score-panel-title {
                font-size: 1rem;
                font-weight: 700;
                color: #1e293b;
                margin-bottom: 8px;
            }
            .score-issues-sub {
                font-size: 0.85rem;
                color: #64748b;
                font-weight: 500;
                margin-top: 2px;
            }
            .score-section-block {
                padding: 14px 18px;
                border-bottom: 1px solid #f1f5f9;
            }
            .score-section-block:last-child {
                border-bottom: none;
            }
            .score-cat-head {
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.05em;
                color: #64748b;
                text-transform: uppercase;
                margin-bottom: 10px;
            }
            .score-cat-pct {
                background: #f1f5f9;
                color: #334155;
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 0.78rem;
                font-weight: 700;
            }
            .diag-mini-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 6px 0;
                font-size: 0.87rem;
                color: #1e293b;
                font-weight: 500;
            }
            .pill-ok {
                background: #ecfdf5;
                color: #059669;
                border: 1px solid #a7f3d0;
                border-radius: 999px;
                padding: 2px 10px;
                font-size: 0.75rem;
                font-weight: 600;
            }
            .pill-warn {
                background: #fffbeb;
                color: #d97706;
                border: 1px solid #fde68a;
                border-radius: 999px;
                padding: 2px 10px;
                font-size: 0.75rem;
                font-weight: 600;
            }
            .pill-bad {
                background: #fef2f2;
                color: #dc2626;
                border: 1px solid #fecaca;
                border-radius: 999px;
                padding: 2px 10px;
                font-size: 0.75rem;
                font-weight: 600;
            }

            /* Diagnostic Feed & Suggestion Cards */
            .feed-item {
                padding: 14px 0;
                border-bottom: 1px solid #f1f5f9;
            }
            .feed-item:last-child {
                border-bottom: none;
                padding-bottom: 2px;
            }
            .feed-title {
                font-size: 0.95rem;
                font-weight: 700;
                color: #0f172a;
                margin-bottom: 4px;
            }
            .feed-desc {
                font-size: 0.89rem;
                color: #475569;
                line-height: 1.5;
            }
            .feed-tip {
                font-size: 0.81rem;
                color: #64748b;
                margin-top: 4px;
            }
            .suggestion-row {
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                gap: 12px;
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 12px 14px;
                margin-bottom: 10px;
            }
            .suggestion-text {
                font-size: 0.89rem;
                color: #1e293b;
                line-height: 1.45;
            }
            .impact-tag {
                white-space: nowrap;
                font-size: 0.72rem;
                font-weight: 700;
                border-radius: 999px;
                padding: 3px 9px;
            }
            .impact-high {
                background: #eff6ff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
            }
            .impact-quick {
                background: #ecfdf5;
                color: #047857;
                border: 1px solid #a7f3d0;
            }

            /* Skill Pills */
            .skill-wrap {
                display: flex;
                flex-wrap: wrap;
                gap: 7px;
                margin-top: 6px;
                margin-bottom: 12px;
            }
            .skill-chip {
                display: inline-block;
                padding: 5px 12px;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 600;
            }
            .chip-match {
                background: #ecfdf5;
                color: #047857;
                border: 1px solid #a7f3d0;
            }
            .chip-req {
                background: #fef2f2;
                color: #b91c1c;
                border: 1px solid #fecaca;
            }
            .chip-pref {
                background: #fffbeb;
                color: #b45309;
                border: 1px solid #fde68a;
            }
            .chip-role {
                background: #eff6ff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
            }

            /* Section Grid */
            .section-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
                gap: 10px;
                margin-top: 6px;
            }
            .section-box {
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 12px 14px;
                background: #f8fafc;
            }

            /* Rewrite Box */
            .rewrite-card {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 14px 16px;
                margin-bottom: 10px;
            }
            .rewrite-before {
                color: #64748b;
                font-size: 0.86rem;
                margin-bottom: 6px;
            }
            .rewrite-after {
                color: #0f172a;
                font-size: 0.92rem;
                font-weight: 600;
                margin-bottom: 4px;
            }
            .rewrite-why {
                color: #2563eb;
                font-size: 0.8rem;
                font-weight: 500;
            }

            /* Clean SaaS Tabs inside Results Panel */
            div[data-baseweb="tab-list"] {
                gap: 6px;
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 14px;
                padding: 6px;
                margin-bottom: 14px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
            }
            button[data-baseweb="tab"] {
                border-radius: 10px !important;
                padding: 8px 14px !important;
                font-size: 0.88rem !important;
                font-weight: 600 !important;
                color: #475569 !important;
                border: none !important;
                background: transparent !important;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                background: #eff6ff !important;
                color: #2563eb !important;
            }
            div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {
                display: none !important;
            }

            /* Buttons */
            .stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%) !important;
                border: none !important;
                border-radius: 12px !important;
                font-weight: 600 !important;
                padding: 0.62rem 1.35rem !important;
                box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25) !important;
            }
            .stButton > button[kind="secondary"] {
                border-radius: 10px !important;
                border: 1px solid #e2e8f0 !important;
                background: #ffffff !important;
                font-weight: 600 !important;
                color: #334155 !important;
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )


def ensure_analysis_diagnostics(
    analysis: AnalysisResult,
) -> tuple[ContentDiagnostics, float, float]:
    """Safely return or backfill diagnostics if an older AnalysisResult is in session_state."""
    diag = getattr(analysis, "content_diagnostics", None)
    expected_sections = {"summary", "skills", "experience", "education", "projects"}
    found_sections = set(analysis.parsed_resume.sections.keys()) & expected_sections

    if diag is None:
        audits = getattr(analysis, "bullet_audits", [])
        if audits and not hasattr(audits[0], "starting_verb"):
            audits = audit_bullets([b.text for b in audits])
        diag = compute_content_diagnostics(
            audits,
            word_count=analysis.parsed_resume.word_count,
            has_email=bool(analysis.parsed_resume.email),
            sections_count=len(found_sections),
        )

    content_score = getattr(analysis, "content_score", None)
    if content_score is None or content_score == 0.0:
        content_score = round(0.55 * analysis.impact_score + 0.45 * analysis.ats_completeness, 1)

    sections_score = getattr(analysis, "sections_score", None)
    if sections_score is None or (sections_score == 0.0 and found_sections):
        sections_score = round((len(found_sections) / len(expected_sections)) * 100.0, 1)

    return diag, float(content_score), float(sections_score)


def render_top_navbar(
    candidate_name: str | None = None,
    predicted_role: str | None = None,
    has_ai_key: bool = False,
) -> None:
    """Render dynamic, minimal SaaS top bar reflecting current session context."""
    if candidate_name and predicted_role:
        right_html = (
            f'<div class="saas-nav-meta">'
            f'<span>Analyzing: <strong style="color:#0f172a;">{html.escape(candidate_name)}</strong></span>'
            f'<span class="saas-status-pill">{html.escape(predicted_role)}</span>'
            f"</div>"
        )
    else:
        pill = "AI Coach Ready" if has_ai_key else "ATS & Job Match"
        right_html = f'<span class="saas-status-pill">{html.escape(pill)}</span>'

    st.markdown(
        _clean_html(
            f"""
            <div class="saas-navbar">
                <div class="saas-brand">
                    <span class="saas-logo-dot">R</span>
                    <span>ResumeIQ</span>
                </div>
                {right_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _pill(issues: int, label_zero: str = "No issues", warn_only: bool = False) -> str:
    if issues <= 0:
        return f'<span class="pill-ok">{html.escape(label_zero)}</span>'
    noun = "issue" if issues == 1 else "issues"
    cls = "pill-warn" if (warn_only or issues <= 2) else "pill-bad"
    return f'<span class="{cls}">{issues} {noun}</span>'


def render_left_score_card(analysis: AnalysisResult) -> None:
    """Render sticky left score card with SVG arc gauge and live diagnostic pills."""
    score = int(round(analysis.overall_score))
    diag, content_score, sections_score = ensure_analysis_diagnostics(analysis)

    if score >= 80:
        accent = "#10b981"
        hero_bg = "linear-gradient(180deg, #ecfdf5 0%, #ffffff 100%)"
        verdict = "STRONG MATCH"
    elif score >= 62:
        accent = "#f59e0b"
        hero_bg = "linear-gradient(180deg, #fffbeb 0%, #ffffff 100%)"
        verdict = "NEEDS IMPROVEMENT"
    else:
        accent = "#ef4444"
        hero_bg = "linear-gradient(180deg, #fef2f2 0%, #ffffff 100%)"
        verdict = "NEEDS WORK"

    readability_issues = diag.readability_issues
    exp_issues = 0 if analysis.experience_score >= 80 else 1
    quant_issues = diag.unquantified_bullets
    rep_issues = diag.repetition_issues
    len_issues = 1 if diag.length_issue else 0
    bullet_issues = diag.bullet_consistency_issues
    missing_req_issues = len(analysis.missing_required_skills)

    total_issues = (
        readability_issues
        + exp_issues
        + (1 if quant_issues > 0 else 0)
        + (1 if rep_issues > 0 else 0)
        + len_issues
        + (1 if bullet_issues > 0 else 0)
        + (1 if missing_req_issues > 0 else 0)
    )

    arc_len = math.pi * 74.0
    filled_len = max(0.0, min(1.0, analysis.overall_score / 100.0)) * arc_len
    angle_rad = math.pi * (1.0 - max(0.0, min(1.0, analysis.overall_score / 100.0)))
    knob_x = 100.0 + 74.0 * math.cos(angle_rad)
    knob_y = 95.0 - 74.0 * math.sin(angle_rad)

    job_match_pct = int(round(0.55 * analysis.skill_coverage + 0.45 * analysis.similarity.semantic_similarity))
    content_pct = int(round(content_score))
    sections_pct = int(round(sections_score))

    expected = [
        ("Summary", "summary" in analysis.parsed_resume.sections),
        ("Skills", "skills" in analysis.parsed_resume.sections),
        ("Experience", "experience" in analysis.parsed_resume.sections),
        ("Education", "education" in analysis.parsed_resume.sections),
        ("Projects", "projects" in analysis.parsed_resume.sections),
    ]
    section_rows = "".join(
        f'<div class="diag-mini-row"><span>{"✅" if ok else "⚠️"} {name}</span>'
        f'{"<span class=\"pill-ok\">Detected</span>" if ok else "<span class=\"pill-warn\">Missing</span>"}</div>'
        for name, ok in expected
    )

    card_html = _clean_html(
        f"""
        <div class="score-panel">
            <div class="score-panel-hero" style="background: {hero_bg};">
                <div class="score-panel-title">Your Score</div>
                <svg viewBox="0 0 200 112" width="190" height="106" style="display:block;margin:0 auto;">
                    <path d="M 26 95 A 74 74 0 0 1 174 95" fill="none" stroke="#e2e8f0" stroke-width="11" stroke-linecap="round" />
                    <path d="M 26 95 A 74 74 0 0 1 174 95" fill="none" stroke="{accent}" stroke-width="11" stroke-linecap="round"
                          stroke-dasharray="{filled_len:.1f} {arc_len:.1f}" />
                    <circle cx="{knob_x:.1f}" cy="{knob_y:.1f}" r="6.5" fill="#ffffff" stroke="{accent}" stroke-width="3.5" />
                    <text x="100" y="76" text-anchor="middle" font-size="34" font-weight="800" fill="{accent}">{score}</text>
                    <text x="100" y="96" text-anchor="middle" font-size="9.5" font-weight="700" letter-spacing="0.8" fill="{accent}">{verdict}</text>
                    <text x="26" y="110" text-anchor="middle" font-size="9" fill="#94a3b8">0</text>
                    <text x="174" y="110" text-anchor="middle" font-size="9" fill="#94a3b8">100</text>
                </svg>
                <div class="score-issues-sub">{total_issues} issue{"s" if total_issues != 1 else ""} found</div>
            </div>

            <div class="score-section-block">
                <div class="score-cat-head">
                    <span>Job Match</span>
                    <span class="score-cat-pct">{job_match_pct}%</span>
                </div>
                <div class="diag-mini-row"><span>Skill Coverage</span><span class="pill-ok" style="background:#eff6ff;color:#1d4ed8;border-color:#bfdbfe;">{int(round(analysis.skill_coverage))}%</span></div>
                <div class="diag-mini-row"><span>Missing Required Skills</span>{_pill(missing_req_issues)}</div>
            </div>

            <div class="score-section-block">
                <div class="score-cat-head">
                    <span>Content</span>
                    <span class="score-cat-pct">{content_pct}%</span>
                </div>
                <div class="diag-mini-row"><span>✅ ATS Readability</span>{_pill(readability_issues)}</div>
                <div class="diag-mini-row"><span>✅ Experience Detail</span>{_pill(exp_issues, warn_only=True)}</div>
                <div class="diag-mini-row"><span>🎯 Quantify Impact</span>{_pill(quant_issues)}</div>
                <div class="diag-mini-row"><span>🔁 Repetition</span>{_pill(rep_issues, warn_only=True)}</div>
                <div class="diag-mini-row"><span>📏 Length</span>{_pill(len_issues, warn_only=True)}</div>
                <div class="diag-mini-row"><span>📝 Bullets Consistency</span>{_pill(bullet_issues, warn_only=True)}</div>
            </div>

            <div class="score-section-block">
                <div class="score-cat-head">
                    <span>Sections</span>
                    <span class="score-cat-pct">{sections_pct}%</span>
                </div>
                {section_rows}
            </div>
        </div>
        """
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_skill_pills(label: str, skills: list[str], variant: str = "match") -> None:
    """Render colored skill chips."""
    cls_map = {
        "match": "chip-match",
        "req": "chip-req",
        "pref": "chip-pref",
        "role": "chip-role",
    }
    chip_cls = cls_map.get(variant, "chip-role")
    if skills:
        chips = "".join(f'<span class="skill-chip {chip_cls}">{html.escape(s)}</span>' for s in skills)
    else:
        chips = '<span style="color:#94a3b8;font-size:0.86rem;">None</span>'
    st.markdown(
        _clean_html(
            f"""
            <div style="margin-top:8px;">
                <div style="font-size:0.78rem;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.04em;">{html.escape(label)}</div>
                <div class="skill-wrap">{chips}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_diagnostic_feed_item(icon: str, title: str, description: str, tip: str = "") -> str:
    """Return HTML for a single clean diagnostic row."""
    tip_html = f'<div class="feed-tip">{html.escape(tip)}</div>' if tip else ""
    return _clean_html(
        f"""
        <div class="feed-item">
            <div class="feed-title">{icon} &nbsp;{html.escape(title)}</div>
            <div class="feed-desc">{html.escape(description)}</div>
            {tip_html}
        </div>
        """
    )


def render_suggestion_row(text: str, tag: str = "High Impact", quick: bool = False) -> str:
    """Return HTML for a prioritized improvement suggestion card."""
    tag_cls = "impact-quick" if quick else "impact-high"
    return _clean_html(
        f"""
        <div class="suggestion-row">
            <div class="suggestion-text">{html.escape(text)}</div>
            <span class="impact-tag {tag_cls}">{html.escape(tag)}</span>
        </div>
        """
    )
