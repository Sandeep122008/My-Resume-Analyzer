"""Plotly visualization builders styled for the ResumeIQ SaaS UI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ml.scorer import AnalysisResult


def _apply_saas_layout(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#1e293b", size=12),
        margin=dict(l=16, r=20, t=46, b=20),
    )
    return fig


def make_radar_chart(result: AnalysisResult) -> go.Figure:
    """Create a 5-dimension radar chart for candidate fit breakdown."""
    categories = [
        "Semantic Match",
        "Skill Coverage",
        "Experience Fit",
        "Quantified Impact",
        "ATS Structure",
    ]
    values = [
        result.similarity.semantic_similarity,
        result.skill_coverage,
        result.experience_score,
        result.impact_score,
        result.ats_completeness,
    ]
    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.18)",
            line=dict(color="#2563eb", width=2.5),
            name="Profile",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(248, 250, 252, 0.6)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#e2e8f0"),
            angularaxis=dict(gridcolor="#e2e8f0"),
        ),
        showlegend=False,
        title="5-Dimension Fit Profile",
    )
    return _apply_saas_layout(fig, height=300)


def make_role_prob_chart(probabilities: dict[str, float]) -> go.Figure:
    """Create a horizontal bar chart of predicted role alignment."""
    df = pd.DataFrame(
        [{"Role": role, "Fit %": round(prob * 100, 1)} for role, prob in probabilities.items()]
    ).sort_values("Fit %", ascending=True)
    fig = px.bar(
        df,
        x="Fit %",
        y="Role",
        orientation="h",
        text="Fit %",
        title="Role Alignment Breakdown",
        color="Fit %",
        color_continuous_scale=["#93c5fd", "#2563eb"],
    )
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(xaxis_range=[0, 112], coloraxis_showscale=False, yaxis_title="")
    return _apply_saas_layout(fig, height=270)


def make_skill_gap_chart(gap_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Plot Market Demand % vs Candidate Supply % for top gap skills."""
    subset = gap_df.head(top_n).sort_values("gap_pct", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=subset["skill_name"],
            x=subset["demand_pct"],
            name="Job Demand (%)",
            orientation="h",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            y=subset["skill_name"],
            x=subset["supply_pct"],
            name="Candidate Supply (%)",
            orientation="h",
            marker_color="#10b981",
        )
    )
    fig.update_layout(
        barmode="group",
        title=f"Top {len(subset)} In-Demand Skills vs. Candidate Supply",
        xaxis_title="Share (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_saas_layout(fig, height=440)


def make_score_distribution_chart(evals_df: pd.DataFrame) -> go.Figure:
    """Plot overall score distribution colored by target role."""
    fig = px.histogram(
        evals_df,
        x="overall_score",
        color="role_family",
        nbins=15,
        title="Candidate Score Distribution by Role",
        labels={"overall_score": "Match Score", "role_family": "Target Role"},
        barmode="overlay",
        opacity=0.8,
        color_discrete_sequence=["#2563eb", "#10b981", "#f59e0b", "#6366f1"],
    )
    fig.add_vline(x=75, line_dash="dash", line_color="#0f172a", annotation_text="Shortlist (75)")
    return _apply_saas_layout(fig, height=440)


def make_confusion_matrix_chart(cm: list[list[int]], labels: list[str]) -> go.Figure:
    """Create an annotated Plotly heatmap for the classifier confusion matrix."""
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Role", y="Actual Role", color="Count"),
        title="Role Classifier Validation Matrix (5-Fold CV)",
    )
    return _apply_saas_layout(fig, height=390)
