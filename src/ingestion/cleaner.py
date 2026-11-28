"""Text normalization and bullet extraction utilities."""

from __future__ import annotations

import re

BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•●▪◦‣▸\-*–—]|\d+[.)])\s+")


def normalize_text(text: str) -> str:
    """Normalize line endings, non-breaking spaces, and excessive blank lines."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return "\n".join(line.strip() for line in cleaned.splitlines()).strip()


def extract_bullets(text: str) -> list[str]:
    """Extract experience/project bullet points from resume text."""
    bullets: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if BULLET_PREFIX_RE.match(line):
            cleaned = BULLET_PREFIX_RE.sub("", line).strip()
            if len(cleaned.split()) >= 4:
                bullets.append(cleaned)
    return bullets
