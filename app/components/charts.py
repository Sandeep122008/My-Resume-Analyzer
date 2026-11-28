"""Plotly visualization builders for the Resume Analyzer BI dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ml.scorer import AnalysisResult


def make_gauge_chart(score: float, title: str = "Overall ATS & Fit Score") -> go.Figure:
    """Create a KPI gauge chart for overall match score."""
    color = "#16a34a" if score >= 75 else ("#d97706" if score >= 55 else "#dc2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 28}},
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 55], "color": "rgba(220, 38, 38, 0.12)"},
                    {"range": [55, 75], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [75, 100], "color": "rgba(22, 163, 74, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": 75,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def make_radar_chart(result: AnalysisResult) -> go.Figure:
    """Create a 5-dimension radar chart for candidate fit breakdown."""
    categories = [
        "Semantic Match",
        "Skill Coverage",
        "Experience Fit",
        "Quantified Impact",
        "ATS Completeness",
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
            fillcolor="rgba(37, 99, 235, 0.22)",
            line=dict(color="#2563eb", width=2),
            name="Candidate",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=310,
        margin=dict(l=45, r=45, t=35, b=25),
        title="5-Dimension Fit Profile",
    )
    return fig


def make_role_prob_chart(probabilities: dict[str, float]) -> go.Figure:
    """Create a horizontal bar chart of predicted role probabilities."""
    df = pd.DataFrame(
        [{"Role": role, "Probability": round(prob * 100, 1)} for role, prob in probabilities.items()]
    ).sort_values("Probability", ascending=True)
    fig = px.bar(
        df,
        x="Probability",
        y="Role",
        orientation="h",
        text="Probability",
        title="ML Role Classifier Probabilities (%)",
        color="Probability",
        color_continuous_scale="Blues",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=270,
        margin=dict(l=10, r=30, t=45, b=10),
        xaxis_range=[0, 110],
        coloraxis_showscale=False,
    )
    return fig


def make_skill_gap_chart(gap_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Plot Market Demand % vs Candidate Supply % for top gap skills."""
    subset = gap_df.head(top_n).sort_values("gap_pct", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=subset["skill_name"],
            x=subset["demand_pct"],
            name="JD Demand (%)",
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
        title=f"Top {len(subset)} Skills: Market Demand vs. Candidate Supply (%)",
        xaxis_title="Percentage (%)",
        height=460,
        margin=dict(l=10, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_score_distribution_chart(evals_df: pd.DataFrame) -> go.Figure:
    """Plot overall score distribution colored by role family."""
    fig = px.histogram(
        evals_df,
        x="overall_score",
        color="role_family",
        nbins=15,
        title="Evaluation Score Distribution by Target Role",
        labels={"overall_score": "Overall Fit Score", "role_family": "Target Role"},
        barmode="overlay",
        opacity=0.75,
    )
    fig.add_vline(x=75, line_dash="dash", line_color="#111827", annotation_text="Shortlist (75)")
    fig.update_layout(height=360, margin=dict(l=15, r=15, t=45, b=20))
    return fig


def make_confusion_matrix_chart(cm: list[list[int]], labels: list[str]) -> go.Figure:
    """Create an annotated Plotly heatmap for the classifier confusion matrix."""
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Role", y="True Role", color="Count"),
        title="Role Classifier 5-Fold Cross-Validation Confusion Matrix",
    )
    fig.update_layout(height=390, margin=dict(l=20, r=20, t=50, b=20))
    return fig
