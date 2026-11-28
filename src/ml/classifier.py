"""Supervised ML Role Classifier trained with Scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import ROLE_MODEL_PATH

ROLE_CLASSES = [
    "Data Analyst",
    "Data Scientist",
    "ML Engineer",
    "Python Developer",
    "Data Engineer",
]

# Curated multi-variation training corpus per role family for reliable baseline generalization.
_BASE_TRAINING_CORPUS: dict[str, list[str]] = {
    "Data Analyst": [
        "SQL PostgreSQL Tableau Power BI Excel pivot tables KPI dashboards cohort analysis funnel conversion A/B testing reporting",
        "Data Analyst experienced in SQL window functions CTEs Looker Studio Google BigQuery data visualization stakeholder reporting",
        "Business Data Analyst skilled in Python pandas matplotlib seaborn SQL queries revenue churn retention dashboarding Excel",
        "Marketing Analytics specialist A/B testing hypothesis testing SQL BigQuery Tableau dashboards conversion optimization metrics",
        "Product Data Analyst SQL funnel analysis user segmentation cohort retention Power BI DAX data storytelling",
        "Operations Data Analyst Excel forecasting SQL reporting KPI tracking variance analysis automated dashboards",
        "Financial Data Analyst SQL T-SQL Excel VBA Power BI financial modeling KPI reporting trend analysis",
        "Junior Data Analyst Python pandas SQLite SQL joins aggregations exploratory data analysis EDA Plotly charts",
    ],
    "Data Scientist": [
        "Data Scientist Python scikit-learn statistics hypothesis testing regression classification XGBoost feature engineering SHAP",
        "Applied Data Scientist predictive modeling churn propensity scoring A/B experimentation Bayesian inference SciPy statsmodels",
        "Senior Data Scientist NLP clustering segmentation time series forecasting ARIMA Prophet Python SQL experimentation",
        "Data Science specialist exploratory data analysis feature selection cross validation ROC-AUC customer lifetime value modeling",
        "Quantitative Data Scientist causal inference uplift modeling logistic regression random forest Python BigQuery",
        "Data Scientist end-to-end modeling from SQL data extraction to scikit-learn pipelines SHAP explainability executive insights",
        "Statistical Data Scientist PCA dimensionality reduction K-Means clustering hypothesis testing p-value Python R",
        "Predictive Analytics Data Scientist LightGBM hyperparameter tuning Optuna cross-validation precision recall modeling",
    ],
    "ML Engineer": [
        "Machine Learning Engineer PyTorch TensorFlow deep learning transformers HuggingFace FastAPI Docker MLflow model deployment",
        "AI ML Engineer LLM RAG Gemini API prompt engineering vector embeddings sentence-transformers REST API inference latency",
        "Senior ML Engineer training neural networks NLP computer vision OpenCV Kubernetes CI/CD model registry monitoring",
        "Applied AI Engineer building LLM agents structured output retrieval augmented generation LangChain FastAPI Docker AWS",
        "MLOps and ML Engineer feature stores SageMaker Vertex AI model serving quantization batch inference monitoring",
        "NLP Machine Learning Engineer spaCy BERT fine-tuning text classification semantic search embeddings Python PyTorch",
        "Computer Vision ML Engineer PyTorch CNN object detection image segmentation ONNX TensorRT deployment pipelines",
        "Production ML Engineer scikit-learn XGBoost FastAPI microservices Docker GitHub Actions automated retraining",
    ],
    "Python Developer": [
        "Python Developer FastAPI Flask Django REST APIs PostgreSQL SQLAlchemy Pytest OOP unit testing microservices Docker",
        "Backend Python Engineer async asyncio API design Pydantic validation PostgreSQL Redis Git CI/CD clean architecture",
        "Python Software Engineer automated testing pytest refactoring design patterns CLI tools API integration AWS",
        "Full-stack Python Developer Streamlit FastAPI SQLite RESTful services JSON schema validation authentication",
        "Python Automation Engineer scripting web scraping BeautifulSoup APIs ETL scripts logging error handling Git",
        "Senior Python Backend Developer scalable APIs uvicorn FastAPI SQLAlchemy query optimization unit integration tests",
        "Software Developer Python OOP data structures algorithms REST APIs Docker GitHub Actions code quality",
        "Python Platform Engineer internal developer tools SDKs FastAPI pydantic type hints pytest test coverage",
    ],
    "Data Engineer": [
        "Data Engineer ETL ELT Apache Airflow PySpark dbt Snowflake BigQuery Redshift star schema dimensional data modeling",
        "Senior Data Engineer streaming Kafka Spark SQL pipelines data warehouse partitioning lakehouse AWS S3",
        "Analytics Engineer dbt SQL CTEs window functions Snowflake dimensional modeling data quality testing Airflow",
        "Big Data Engineer PySpark Hadoop Hive Parquet delta lake distributed ETL pipelines cloud data warehouse",
        "Cloud Data Engineer GCP BigQuery Dataflow Airflow Python SQL automated ingestion schema evolution",
        "ETL Data Engineer PostgreSQL Python SQLAlchemy incremental loads orchestration scheduling monitoring SLAs",
        "Data Platform Engineer Kafka real-time ingestion Snowflake dbt transformations CI/CD data lineage",
        "Database & Data Engineer data modeling normalization indexing query tuning SQL ETL pipelines Azure Data Factory",
    ],
}


@dataclass
class RolePrediction:
    """Role classification result with class probabilities and top terms."""

    predicted_role: str
    confidence: float
    probabilities: dict[str, float]
    top_terms: list[str]


def _build_training_samples() -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for role, docs in _BASE_TRAINING_CORPUS.items():
        for doc in docs:
            texts.append(doc)
            labels.append(role)
            # Add light token-shuffled/focused sub-variants for cross-validation robustness
            tokens = doc.split()
            if len(tokens) > 8:
                texts.append(" ".join(tokens[: len(tokens) // 2 + 3]))
                labels.append(role)
    return texts, labels


def train_and_save_role_classifier(model_path: Path | str = ROLE_MODEL_PATH) -> dict[str, Any]:
    """Train the Scikit-learn role classifier, evaluate via 5-fold CV, and save artifact."""
    texts, labels = _build_training_samples()

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=3000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.5,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(pipeline, texts, labels, cv=cv)

    accuracy = float(accuracy_score(labels, oof_preds))
    macro_f1 = float(f1_score(labels, oof_preds, average="macro"))
    report = classification_report(labels, oof_preds, labels=ROLE_CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, oof_preds, labels=ROLE_CLASSES).tolist()

    # Fit final model on full curated dataset
    pipeline.fit(texts, labels)

    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = np.array(vectorizer.get_feature_names_out())
    top_features: dict[str, list[str]] = {}
    for idx, cls_name in enumerate(clf.classes_):
        top_idx = np.argsort(clf.coef_[idx])[-8:][::-1]
        top_features[str(cls_name)] = feature_names[top_idx].tolist()

    artifact = {
        "pipeline": pipeline,
        "classes": ROLE_CLASSES,
        "metrics": {
            "cv_accuracy": round(accuracy, 4),
            "cv_macro_f1": round(macro_f1, 4),
            "n_samples": len(texts),
            "classification_report": report,
            "confusion_matrix": cm,
            "top_features": top_features,
        },
    }

    target_path = Path(model_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, target_path)
    return artifact


def load_role_artifact(model_path: Path | str = ROLE_MODEL_PATH) -> dict[str, Any]:
    """Load persisted role classifier artifact, training it first if absent."""
    path = Path(model_path)
    if not path.exists():
        return train_and_save_role_classifier(path)
    return joblib.load(path)


def predict_role(text: str, model_path: Path | str = ROLE_MODEL_PATH) -> RolePrediction:
    """Predict target role family and class probabilities for a resume."""
    if not text.strip():
        uniform = {role: round(1.0 / len(ROLE_CLASSES), 4) for role in ROLE_CLASSES}
        return RolePrediction(
            predicted_role="Data Analyst",
            confidence=0.2,
            probabilities=uniform,
            top_terms=[],
        )

    artifact = load_role_artifact(model_path)
    pipeline: Pipeline = artifact["pipeline"]
    probs = pipeline.predict_proba([text])[0]
    classes = [str(c) for c in pipeline.classes_]

    prob_map = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs)}
    best_idx = int(np.argmax(probs))
    best_role = classes[best_idx]
    confidence = round(float(probs[best_idx]), 4)

    # Identify top matching vocabulary terms in this resume for explainability
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    vec = vectorizer.transform([text]).toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    nonzero_idx = np.where(vec > 0)[0]
    sorted_idx = nonzero_idx[np.argsort(vec[nonzero_idx])[::-1]][:8]
    top_terms = [str(feature_names[i]) for i in sorted_idx]

    return RolePrediction(
        predicted_role=best_role,
        confidence=confidence,
        probabilities=dict(sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)),
        top_terms=top_terms,
    )
