"""NLP extraction for skills, years of experience, and quantified bullet impact."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from src.nlp.skill_taxonomy import SKILL_TAXONOMY, SkillMatch

EXPLICIT_YEARS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp|working|in\b)",
    re.IGNORECASE,
)

YEAR_RANGE_RE = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)

QUANTIFIED_METRIC_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*%|\$\s*\d+(?:[.,]\d+)?\s*[kmbKMB]?|\b\d+(?:\.\d+)?x\b|"
    r"\b\d{1,3}(?:,\d{3})+\b|\b\d+(?:\.\d+)?\s*(?:k|m|b|hrs?|hours?|days?|ms|seconds?|users?|records?|rows?|pipelines?|models?|dashboards?)\b)",
    re.IGNORECASE,
)

STRONG_ACTION_VERBS = {
    "accelerated", "achieved", "architected", "automated", "built", "created",
    "decreased", "delivered", "deployed", "designed", "developed", "drove",
    "eliminated", "engineered", "enhanced", "established", "evaluated", "forecasted",
    "generated", "identified", "implemented", "improved", "increased", "launched",
    "led", "migrated", "modeled", "optimized", "orchestrated", "predicted",
    "reduced", "refactored", "scaled", "shipped", "streamlined", "trained", "validated",
}

REQUIRED_SECTION_RE = re.compile(r"(?:required|must have|minimum qualifications|requirements)", re.I)
PREFERRED_SECTION_RE = re.compile(r"(?:preferred|nice to have|bonus|plus|desired)", re.I)


@dataclass
class BulletAudit:
    """Audit result for a single resume bullet point."""

    text: str
    has_quantified_impact: bool
    has_action_verb: bool
    matched_metrics: list[str]
    starting_verb: str = ""


@dataclass
class ContentDiagnostics:
    """Real NLP diagnostics for repetition, bullet consistency, and length."""

    repeated_verbs: dict[str, int]
    repetition_issues: int
    unquantified_bullets: int
    bullet_consistency_issues: int
    length_issue: bool
    readability_issues: int


def _compile_skill_patterns() -> list[tuple[str, str, list[re.Pattern[str]]]]:
    compiled: list[tuple[str, str, list[re.Pattern[str]]]] = []
    for canonical, (category, aliases) in SKILL_TAXONOMY.items():
        patterns = []
        for alias in aliases:
            escaped = re.escape(alias)
            # Use non-alphanumeric boundaries so short aliases like 'r' or 'ml' don't match inside words.
            patterns.append(re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE))
        compiled.append((canonical, category, patterns))
    return compiled


_COMPILED_SKILLS = _compile_skill_patterns()


def extract_skills(text: str) -> list[SkillMatch]:
    """Extract normalized skills present in text using taxonomy alias matching."""
    if not text:
        return []
    found: list[SkillMatch] = []
    for canonical, category, patterns in _COMPILED_SKILLS:
        hits = sum(len(pat.findall(text)) for pat in patterns)
        if hits > 0:
            confidence = min(1.0, 0.80 + 0.05 * hits)
            found.append(SkillMatch(name=canonical, category=category, confidence=round(confidence, 2)))
    return sorted(found, key=lambda s: (s.category, s.name))


def extract_jd_skills(jd_text: str) -> list[tuple[str, str, str]]:
    """Extract JD skills tagged as 'required' or 'preferred'."""
    if not jd_text:
        return []

    lines = jd_text.splitlines()
    preferred_chunks: list[str] = []
    required_chunks: list[str] = []
    in_preferred = False

    for line in lines:
        if PREFERRED_SECTION_RE.search(line):
            in_preferred = True
        elif REQUIRED_SECTION_RE.search(line):
            in_preferred = False
        if in_preferred:
            preferred_chunks.append(line)
        else:
            required_chunks.append(line)

    req_skills = {s.name: s for s in extract_skills("\n".join(required_chunks))}
    pref_skills = {s.name: s for s in extract_skills("\n".join(preferred_chunks))}

    results: list[tuple[str, str, str]] = []
    for name, skill in req_skills.items():
        results.append((name, skill.category, "required"))
    for name, skill in pref_skills.items():
        if name not in req_skills:
            results.append((name, skill.category, "preferred"))

    return sorted(results, key=lambda item: (item[2], item[0]))


def estimate_years_experience(text: str) -> float:
    """Estimate years of experience from explicit claims and work-history date ranges."""
    if not text:
        return 0.0

    explicit_values = [float(match.group(1)) for match in EXPLICIT_YEARS_RE.finditer(text)]
    current_year = datetime.now().year
    span_years: list[tuple[int, int]] = []

    for start_str, end_str in YEAR_RANGE_RE.finditer(text) and [
        (m.group(1), m.group(2)) for m in YEAR_RANGE_RE.finditer(text)
    ]:
        start_y = int(start_str)
        end_y = current_year if end_str.lower() in {"present", "current", "now"} else int(end_str)
        if 1985 <= start_y <= end_y <= current_year + 1 and (end_y - start_y) <= 40:
            span_years.append((start_y, end_y))

    total_span = 0.0
    if span_years:
        # Merge overlapping intervals to avoid double-counting parallel roles/education.
        span_years.sort()
        merged: list[list[int]] = [[span_years[0][0], span_years[0][1]]]
        for s, e in span_years[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        total_span = float(sum(max(1, e - s) for s, e in merged))
        # Cap heuristic date-span slightly if education spans were also present without explicit claim
        total_span = min(total_span, 20.0)

    if explicit_values and total_span > 0:
        return round(max(max(explicit_values), total_span * 0.8), 1)
    if explicit_values:
        return round(min(max(explicit_values), 30.0), 1)
    return round(total_span, 1)


def estimate_jd_min_experience(jd_text: str) -> tuple[float, str]:
    """Extract minimum experience years and infer seniority label from a JD."""
    matches = [float(m.group(1)) for m in EXPLICIT_YEARS_RE.finditer(jd_text)]
    if not matches:
        alt = re.findall(r"(\d+)\s*\+?\s*(?:years?|yrs?)", jd_text, re.IGNORECASE)
        matches = [float(x) for x in alt if float(x) <= 20]
    min_exp = min(matches) if matches else 0.0

    lower = jd_text.lower()
    if any(k in lower for k in ["principal", "staff", "lead ", "senior", "sr."]):
        seniority = "Senior"
    elif any(k in lower for k in ["intern", "junior", "entry level", "entry-level", "fresher", "associate"]):
        seniority = "Entry-Level"
    elif min_exp >= 5:
        seniority = "Senior"
    elif min_exp >= 2:
        seniority = "Mid-Level"
    else:
        seniority = "Entry / Mid-Level"
    return round(min_exp, 1), seniority


def audit_bullets(bullets: list[str]) -> list[BulletAudit]:
    """Inspect each bullet point for quantified metrics and strong action verbs."""
    audits: list[BulletAudit] = []
    for bullet in bullets:
        metrics = [m.group(0) for m in QUANTIFIED_METRIC_RE.finditer(bullet)]
        first_word = re.sub(r"[^a-zA-Z]", "", bullet.split()[0]).lower() if bullet.split() else ""
        has_action = first_word in STRONG_ACTION_VERBS
        audits.append(
            BulletAudit(
                text=bullet,
                has_quantified_impact=bool(metrics),
                has_action_verb=has_action,
                matched_metrics=metrics,
                starting_verb=first_word,
            )
        )
    return audits


def compute_content_diagnostics(
    audits: list[BulletAudit],
    *,
    word_count: int,
    has_email: bool,
    sections_count: int,
) -> ContentDiagnostics:
    """Compute real repetition, bullet consistency, length, and readability diagnostics."""
    verb_counts: dict[str, int] = {}
    for b in audits:
        if b.starting_verb:
            verb_counts[b.starting_verb] = verb_counts.get(b.starting_verb, 0) + 1
    repeated = {verb: cnt for verb, cnt in verb_counts.items() if cnt >= 3}
    repetition_issues = sum(cnt - 2 for cnt in repeated.values())

    unquantified = sum(1 for b in audits if not b.has_quantified_impact)
    weak_verbs = sum(1 for b in audits if not b.has_action_verb)
    too_short_or_long = sum(1 for b in audits if len(b.text.split()) < 6 or len(b.text.split()) > 45)
    bullet_consistency_issues = weak_verbs + too_short_or_long

    length_issue = word_count < 200 or word_count > 1100
    readability_issues = 0
    if not has_email:
        readability_issues += 1
    if sections_count < 3:
        readability_issues += 1

    return ContentDiagnostics(
        repeated_verbs=repeated,
        repetition_issues=repetition_issues,
        unquantified_bullets=unquantified,
        bullet_consistency_issues=bullet_consistency_issues,
        length_issue=length_issue,
        readability_issues=readability_issues,
    )
