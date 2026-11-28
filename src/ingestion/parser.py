"""Resume and Job Description document parser (PDF, DOCX, TXT/MD)."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pdfplumber
from docx import Document

from src.ingestion.cleaner import extract_bullets, normalize_text

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "summary": re.compile(r"^(?:professional\s+summary|summary|profile|objective|about\s+me)\b", re.I),
    "skills": re.compile(r"^(?:technical\s+skills|skills|core\s+competencies|tools|tech\s+stack)\b", re.I),
    "experience": re.compile(r"^(?:work\s+experience|professional\s+experience|experience|employment)\b", re.I),
    "projects": re.compile(r"^(?:projects|key\s+projects|academic\s+projects|selected\s+projects)\b", re.I),
    "education": re.compile(r"^(?:education|academic\s+background|qualifications)\b", re.I),
    "certifications": re.compile(r"^(?:certifications|certificates|licenses|awards)\b", re.I),
}

EDUCATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PhD", re.compile(r"\b(?:ph\.?\s*d|doctorate|doctoral)\b", re.I)),
    ("Master's", re.compile(r"\b(?:m\.?\s*s\.?|m\.?\s*sc|m\.?\s*tech|mba|master'?s)\b", re.I)),
    ("Bachelor's", re.compile(r"\b(?:b\.?\s*s\.?|b\.?\s*sc|b\.?\s*tech|b\.?\s*e\.?|bachelor'?s)\b", re.I)),
    ("Associate / Diploma", re.compile(r"\b(?:associate|diploma)\b", re.I)),
]


@dataclass
class ParsedResume:
    """Structured representation of a parsed resume."""

    raw_text: str
    candidate_name: str
    email: str | None
    education_level: str
    sections: dict[str, str] = field(default_factory=dict)
    bullets: list[str] = field(default_factory=list)
    word_count: int = 0
    source_filename: str | None = None


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from uploaded PDF, DOCX, or TXT/MD bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(io.BytesIO(file_bytes))
    if suffix == ".docx":
        return _read_docx(io.BytesIO(file_bytes))
    if suffix in {".txt", ".md"}:
        return normalize_text(file_bytes.decode("utf-8", errors="replace"))
    raise ValueError(f"Unsupported file type '{suffix}'. Please upload PDF, DOCX, TXT, or MD.")


def extract_text_from_path(path: Path | str) -> str:
    """Extract plain text from a file path on disk."""
    file_path = Path(path)
    return extract_text_from_bytes(file_path.read_bytes(), file_path.name)


def _read_pdf(stream: BinaryIO) -> str:
    pages: list[str] = []
    with pdfplumber.open(stream) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text)
    return normalize_text("\n\n".join(pages))


def _read_docx(stream: BinaryIO) -> str:
    doc = Document(stream)
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return normalize_text("\n".join(parts))


def split_sections(text: str) -> dict[str, str]:
    """Segment resume text into canonical sections."""
    sections: dict[str, list[str]] = {"header": []}
    current_section = "header"

    for line in text.splitlines():
        stripped = line.strip().rstrip(":")
        matched_section = None
        if len(stripped.split()) <= 5:
            for section_name, pattern in SECTION_PATTERNS.items():
                if pattern.match(stripped):
                    matched_section = section_name
                    break
        if matched_section:
            current_section = matched_section
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def infer_candidate_name(text: str, filename: str | None = None) -> str:
    """Infer candidate name from top lines of resume or fallback to filename."""
    for line in text.splitlines()[:6]:
        candidate = line.strip()
        if not candidate:
            continue
        if EMAIL_RE.search(candidate) or "http" in candidate.lower() or "linkedin" in candidate.lower():
            continue
        if any(char.isdigit() for char in candidate):
            continue
        words = candidate.split()
        if 1 <= len(words) <= 4 and all(len(w) >= 2 for w in words):
            return candidate.title() if candidate.isupper() else candidate
    if filename:
        return Path(filename).stem.replace("_", " ").replace("-", " ").title()
    return "Candidate"


def detect_education_level(text: str) -> str:
    """Detect highest education degree mentioned in resume."""
    for label, pattern in EDUCATION_PATTERNS:
        if pattern.search(text):
            return label
    return "Not Specified"


def parse_resume_text(text: str, filename: str | None = None) -> ParsedResume:
    """Parse raw resume text into a structured ParsedResume object."""
    normalized = normalize_text(text)
    sections = split_sections(normalized)
    email_match = EMAIL_RE.search(normalized)
    return ParsedResume(
        raw_text=normalized,
        candidate_name=infer_candidate_name(normalized, filename),
        email=email_match.group(0) if email_match else None,
        education_level=detect_education_level(normalized),
        sections=sections,
        bullets=extract_bullets(normalized),
        word_count=len(normalized.split()),
        source_filename=filename,
    )
