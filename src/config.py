"""Centralized configuration and scoring constants."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
SAMPLE_RESUMES_DIR = DATA_DIR / "sample_resumes"
SAMPLE_JDS_DIR = DATA_DIR / "sample_jds"
MODELS_DIR = ROOT_DIR / "models"
SQL_DIR = ROOT_DIR / "src" / "db"

DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "resume_analyzer.db")))
ROLE_MODEL_PATH = MODELS_DIR / "role_classifier.joblib"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()

# Composite ATS & Fit scoring weights (must sum to 1.0)
SCORE_WEIGHTS: dict[str, float] = {
    "semantic_similarity": 0.30,
    "skill_coverage": 0.30,
    "experience_fit": 0.15,
    "impact_density": 0.15,
    "ats_completeness": 0.10,
}

SHORTLIST_THRESHOLD = 75.0
