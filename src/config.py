"""Centralized configuration and scoring constants."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _resolve_writable_dir(preferred: Path, fallback_name: str) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.touch()
        probe.unlink()
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "my_resume_analyzer" / fallback_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


DATA_DIR = ROOT_DIR / "data"
SAMPLE_RESUMES_DIR = DATA_DIR / "sample_resumes"
SAMPLE_JDS_DIR = DATA_DIR / "sample_jds"
MODELS_DIR = _resolve_writable_dir(ROOT_DIR / "models", "models")
RUNTIME_DATA_DIR = _resolve_writable_dir(DATA_DIR, "data")
SQL_DIR = ROOT_DIR / "src" / "db"

DB_PATH = Path(os.getenv("DB_PATH", str(RUNTIME_DATA_DIR / "resume_analyzer.db")))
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
