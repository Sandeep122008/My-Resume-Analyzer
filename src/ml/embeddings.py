"""Lexical (TF-IDF) and dense semantic similarity scoring."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import GEMINI_API_KEY, GEMINI_EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Domain anchor snippets stabilize SVD latent semantic space on 2-document comparisons.
_DOMAIN_ANCHORS = [
    "python sql pandas numpy data analysis tableau power bi dashboard kpi reporting cohort funnel",
    "machine learning scikit-learn xgboost feature engineering cross validation statistics hypothesis testing",
    "deep learning pytorch tensorflow nlp transformers llm rag embeddings fastapi docker mlops",
    "etl elt airflow pyspark snowflake bigquery data warehouse postgresql dimensional modeling dbt",
    "fastapi rest api pytest unit testing object oriented programming git ci cd backend microservices",
]


@dataclass(frozen=True)
class SimilarityScores:
    """Pairwise similarity metrics scaled from 0 to 100."""

    tfidf_similarity: float
    semantic_similarity: float
    embedding_method: str


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """Compute TF-IDF cosine similarity baseline scaled to 0-100."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    # Rescale realistic TF-IDF overlap range [0, 0.65] -> [0, 100] with smooth cap
    scaled = min(100.0, max(0.0, (score / 0.55) * 100.0))
    return round(scaled, 2)


def compute_local_lsa_similarity(resume_text: str, jd_text: str) -> float:
    """Compute latent semantic similarity using TF-IDF + TruncatedSVD over domain anchors."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
    corpus = [resume_text, jd_text, *_DOMAIN_ANCHORS]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    tfidf = vectorizer.fit_transform(corpus)
    n_components = min(6, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    if n_components < 2:
        return compute_tfidf_similarity(resume_text, jd_text)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    latent = svd.fit_transform(tfidf)
    sim = float(cosine_similarity(latent[0:1], latent[1:2])[0][0])
    scaled = min(100.0, max(0.0, ((sim + 0.1) / 1.05) * 100.0))
    return round(scaled, 2)


def compute_gemini_embedding_similarity(
    resume_text: str,
    jd_text: str,
    api_key: str | None = None,
) -> float | None:
    """Compute dense semantic cosine similarity via Gemini Embedding API."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "") or GEMINI_API_KEY).strip()
    if not key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=key, http_options={"timeout": 15})
        response = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=[resume_text[:8000], jd_text[:8000]],
        )
        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) < 2:
            return None
        v1 = np.array(embeddings[0].values, dtype=np.float32)
        v2 = np.array(embeddings[1].values, dtype=np.float32)
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom == 0.0:
            return 0.0
        cos = float(np.dot(v1, v2) / denom)
        # Gemini embeddings for matching documents typically range ~0.45 to 0.90
        scaled = min(100.0, max(0.0, ((cos - 0.35) / 0.55) * 100.0))
        return round(scaled, 2)
    except Exception as exc:
        logger.warning("Gemini embedding fallback triggered: %s", exc)
        return None


def compute_similarity_scores(
    resume_text: str,
    jd_text: str,
    use_gemini_embeddings: bool = True,
) -> SimilarityScores:
    """Compute both TF-IDF baseline and semantic similarity."""
    tfidf_score = compute_tfidf_similarity(resume_text, jd_text)

    if use_gemini_embeddings:
        gemini_score = compute_gemini_embedding_similarity(resume_text, jd_text)
        if gemini_score is not None:
            return SimilarityScores(
                tfidf_similarity=tfidf_score,
                semantic_similarity=gemini_score,
                embedding_method=GEMINI_EMBEDDING_MODEL,
            )

    lsa_score = compute_local_lsa_similarity(resume_text, jd_text)
    # Blend LSA and TF-IDF slightly for stable offline semantic signal
    semantic_offline = round(0.65 * lsa_score + 0.35 * tfidf_score, 2)
    return SimilarityScores(
        tfidf_similarity=tfidf_score,
        semantic_similarity=semantic_offline,
        embedding_method="local-lsa-tfidf",
    )
