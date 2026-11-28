-- Normalized Relational Schema for Resume Analyzer & Talent Intelligence Platform
-- Compatible with SQLite and PostgreSQL (with minor dialect adjustments).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS resumes (
    resume_id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_name TEXT NOT NULL,
    email TEXT,
    source_filename TEXT,
    predicted_role TEXT NOT NULL,
    role_confidence REAL NOT NULL DEFAULT 0.0,
    years_experience REAL NOT NULL DEFAULT 0.0,
    education_level TEXT NOT NULL DEFAULT 'Unknown',
    word_count INTEGER NOT NULL DEFAULT 0,
    bullet_count INTEGER NOT NULL DEFAULT 0,
    quantified_bullets_count INTEGER NOT NULL DEFAULT 0,
    sections_detected INTEGER NOT NULL DEFAULT 0,
    raw_text TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS job_descriptions (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    company TEXT NOT NULL DEFAULT 'Target Company',
    role_family TEXT NOT NULL,
    min_experience REAL NOT NULL DEFAULT 0.0,
    seniority_level TEXT NOT NULL DEFAULT 'Mid-Level',
    raw_text TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id INTEGER PRIMARY KEY AUTOINCREMENT,
    skill_name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resume_skills (
    resume_id INTEGER NOT NULL,
    skill_id INTEGER NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (resume_id, skill_id),
    FOREIGN KEY (resume_id) REFERENCES resumes(resume_id) ON DELETE CASCADE,
    FOREIGN KEY (skill_id) REFERENCES skills(skill_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS job_skills (
    job_id INTEGER NOT NULL,
    skill_id INTEGER NOT NULL,
    requirement_type TEXT NOT NULL CHECK (requirement_type IN ('required', 'preferred')),
    PRIMARY KEY (job_id, skill_id),
    FOREIGN KEY (job_id) REFERENCES job_descriptions(job_id) ON DELETE CASCADE,
    FOREIGN KEY (skill_id) REFERENCES skills(skill_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluations (
    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    resume_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    overall_score REAL NOT NULL,
    tfidf_similarity REAL NOT NULL,
    semantic_similarity REAL NOT NULL,
    skill_coverage REAL NOT NULL,
    experience_score REAL NOT NULL,
    impact_score REAL NOT NULL,
    ats_completeness REAL NOT NULL,
    matched_skills_count INTEGER NOT NULL DEFAULT 0,
    missing_required_count INTEGER NOT NULL DEFAULT 0,
    shortlist_flag INTEGER NOT NULL DEFAULT 0,
    evaluated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (resume_id) REFERENCES resumes(resume_id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_resumes_role ON resumes(predicted_role);
CREATE INDEX IF NOT EXISTS idx_jobs_role_family ON job_descriptions(role_family);
CREATE INDEX IF NOT EXISTS idx_evals_score ON evaluations(overall_score DESC);
CREATE INDEX IF NOT EXISTS idx_evals_resume_job ON evaluations(resume_id, job_id);
