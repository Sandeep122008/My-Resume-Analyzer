-- Analytical SQL Views showcasing CTEs, Window Functions, and Cohort Aggregations

DROP VIEW IF EXISTS vw_candidate_role_rankings;
CREATE VIEW vw_candidate_role_rankings AS
WITH latest_evals AS (
    SELECT
        e.eval_id,
        e.resume_id,
        e.job_id,
        r.candidate_name,
        r.predicted_role,
        r.years_experience,
        r.quantified_bullets_count,
        j.title AS job_title,
        j.role_family,
        e.overall_score,
        e.semantic_similarity,
        e.skill_coverage,
        e.experience_score,
        e.impact_score,
        e.shortlist_flag,
        e.evaluated_at
    FROM evaluations e
    INNER JOIN resumes r ON r.resume_id = e.resume_id
    INNER JOIN job_descriptions j ON j.job_id = e.job_id
)
SELECT
    eval_id,
    resume_id,
    job_id,
    candidate_name,
    predicted_role,
    years_experience,
    quantified_bullets_count,
    job_title,
    role_family,
    ROUND(overall_score, 2) AS overall_score,
    ROUND(semantic_similarity, 2) AS semantic_similarity,
    ROUND(skill_coverage, 2) AS skill_coverage,
    ROUND(experience_score, 2) AS experience_score,
    ROUND(impact_score, 2) AS impact_score,
    shortlist_flag,
    DENSE_RANK() OVER (
        PARTITION BY role_family
        ORDER BY overall_score DESC
    ) AS role_rank,
    ROUND(
        100.0 * PERCENT_RANK() OVER (
            PARTITION BY role_family
            ORDER BY overall_score ASC
        ),
        1
    ) AS role_percentile,
    ROUND(
        AVG(overall_score) OVER (PARTITION BY role_family),
        2
    ) AS role_avg_score,
    evaluated_at
FROM latest_evals;


DROP VIEW IF EXISTS vw_skill_supply_demand_gap;
CREATE VIEW vw_skill_supply_demand_gap AS
WITH totals AS (
    SELECT
        MAX((SELECT COUNT(*) FROM resumes), 1) AS total_resumes,
        MAX((SELECT COUNT(*) FROM job_descriptions), 1) AS total_jobs
),
resume_supply AS (
    SELECT
        skill_id,
        COUNT(DISTINCT resume_id) AS resume_count
    FROM resume_skills
    GROUP BY skill_id
),
job_demand AS (
    SELECT
        skill_id,
        COUNT(DISTINCT job_id) AS job_count,
        SUM(CASE WHEN requirement_type = 'required' THEN 1 ELSE 0 END) AS required_job_count
    FROM job_skills
    GROUP BY skill_id
)
SELECT
    s.skill_name,
    s.category,
    COALESCE(jd.job_count, 0) AS job_demand_count,
    COALESCE(jd.required_job_count, 0) AS required_demand_count,
    COALESCE(rs.resume_count, 0) AS candidate_supply_count,
    ROUND(100.0 * COALESCE(jd.job_count, 0) / t.total_jobs, 1) AS demand_pct,
    ROUND(100.0 * COALESCE(rs.resume_count, 0) / t.total_resumes, 1) AS supply_pct,
    ROUND(
        (100.0 * COALESCE(jd.job_count, 0) / t.total_jobs)
        - (100.0 * COALESCE(rs.resume_count, 0) / t.total_resumes),
        1
    ) AS gap_pct
FROM skills s
CROSS JOIN totals t
LEFT JOIN job_demand jd ON jd.skill_id = s.skill_id
LEFT JOIN resume_supply rs ON rs.skill_id = s.skill_id
WHERE COALESCE(jd.job_count, 0) > 0 OR COALESCE(rs.resume_count, 0) > 0
ORDER BY gap_pct DESC, job_demand_count DESC;


DROP VIEW IF EXISTS vw_experience_cohort_summary;
CREATE VIEW vw_experience_cohort_summary AS
WITH bucketed AS (
    SELECT
        r.resume_id,
        CASE
            WHEN r.years_experience < 2.0 THEN '0-1 yrs (Entry)'
            WHEN r.years_experience < 5.0 THEN '2-4 yrs (Mid)'
            ELSE '5+ yrs (Senior)'
        END AS experience_cohort,
        CASE
            WHEN r.years_experience < 2.0 THEN 1
            WHEN r.years_experience < 5.0 THEN 2
            ELSE 3
        END AS cohort_order,
        r.quantified_bullets_count,
        e.overall_score,
        e.skill_coverage,
        e.shortlist_flag
    FROM evaluations e
    INNER JOIN resumes r ON r.resume_id = e.resume_id
)
SELECT
    experience_cohort,
    COUNT(*) AS evaluation_count,
    COUNT(DISTINCT resume_id) AS unique_candidates,
    ROUND(AVG(overall_score), 2) AS avg_overall_score,
    ROUND(AVG(skill_coverage), 2) AS avg_skill_coverage,
    ROUND(AVG(quantified_bullets_count), 1) AS avg_quantified_bullets,
    ROUND(100.0 * AVG(shortlist_flag), 1) AS shortlist_rate_pct
FROM bucketed
GROUP BY experience_cohort, cohort_order
ORDER BY cohort_order;


DROP VIEW IF EXISTS vw_role_benchmark_kpis;
CREATE VIEW vw_role_benchmark_kpis AS
SELECT
    j.role_family,
    COUNT(e.eval_id) AS total_evaluations,
    ROUND(AVG(e.overall_score), 2) AS avg_overall_score,
    ROUND(MAX(e.overall_score), 2) AS top_score,
    ROUND(AVG(e.tfidf_similarity), 2) AS avg_tfidf_similarity,
    ROUND(AVG(e.semantic_similarity), 2) AS avg_semantic_similarity,
    ROUND(AVG(e.skill_coverage), 2) AS avg_skill_coverage,
    ROUND(100.0 * AVG(e.shortlist_flag), 1) AS shortlist_rate_pct
FROM evaluations e
INNER JOIN job_descriptions j ON j.job_id = e.job_id
GROUP BY j.role_family
ORDER BY avg_overall_score DESC;
