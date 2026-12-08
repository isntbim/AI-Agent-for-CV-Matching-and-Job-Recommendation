"""V3 full-precision aggregation; shared legacy runtime remains byte-identical."""
from datetime import date
from src.parser.match_schemas import ATS_WEIGHTS
from .models import (JobInput, ResumeInput, SalaryPreference, ScorerConfig,
                     runtime_grade, supported_coverage)
from .models_v3 import (ATSDimensionalScoresV3, DimensionResultV3, ScoreResultV3,
                        display_score)
from .normalization import contained_role, country_name, domain_set, normalize, role
from .rules import _latest_title, is_partial_history, relevant_months
from .skills_v3 import score_skills_v3


DEGREE_RANK = {"high_school": 1, "associate": 2, "bachelor": 3, "master": 4, "doctorate": 5}


def _dimension(key, score, supported, basis, rule_id, resume, job) -> DimensionResultV3:
    """One check's result, clamped to 0..100, with the CV and JD quotes behind it."""
    raw = max(0, min(100, score))
    return DimensionResultV3(score=raw, unrounded_score=raw, supported=supported, basis=basis, rule_id=rule_id,
                             evidence=[e.quote for obj in (resume, job) for e in obj.facts.evidence.get(key, [])])


def title_check(resume, job, candidate_title, title_role, config):
    """Same role 100, same role family 70, else 0; neutral when either title is not a known role."""
    cv_role, cv_family = title_role(candidate_title)
    jd_role, jd_family = title_role(job.document.title)
    known_title = bool(cv_role and jd_role and resume.facts.has("title") and job.facts.has("title")
                       and (cv_role == jd_role or (cv_family and jd_family)))
    title_score = 100 if cv_role == jd_role else 70 if cv_family and cv_family == jd_family else 0
    return (title_score if known_title else config.neutral, known_title,
            "canonical_role" if known_title else "missing_title_evidence")


def experience_check(resume, job, as_of_date, title_role, config):
    """Share of the required years covered by relevant work; 100 when the JD asks for none."""
    jd_family = title_role(job.document.title)[1]
    lower_bound = config.experience_policy == "lower_bound"
    # Same role reading as the title dimension, so "GENERAL ACCOUNTANT" vs "Staff Accountant" is relevant work.
    months = relevant_months(resume, job.document.title, as_of_date, role_fn=title_role, lower_bound=lower_bound)
    years = job.document.seniority.min_years
    exp_known = job.facts.has("experience") and resume.facts.has("experience") and months is not None and years is not None
    if exp_known and lower_bound and months < 12 * years and (
            is_partial_history(resume, job.document.title, role_fn=title_role) or (months == 0 and not jd_family)):
        exp_known = False  # a short lower bound, or a JD title with no known role family, cannot show a miss
    if job.facts.has("experience") and (job.facts.no_experience_required or years == 0):
        return 100, True, "explicit_no_experience_requirement"
    if exp_known and years > 0:
        return 100 * min(months / (12 * years), 1), True, "relevant_months_union"
    return config.neutral, False, "missing_duration_or_requirement"


def education_check(resume, job, config):
    """Meets the degree 100, one level below 50, lower 0; 100 when the JD asks for none."""
    minimum = DEGREE_RANK.get(job.facts.minimum_degree)
    attained = max((DEGREE_RANK[d] for d in resume.facts.completed_degrees), default=None)
    if job.facts.has("education") and job.facts.no_education_required:
        return 100, True, "explicit_no_education_requirement"
    if minimum is not None and attained is not None and resume.facts.has("education") and job.facts.has("education"):
        gap = minimum - attained
        return (100 if gap <= 0 else 50 if gap == 1 else 0), True, "completed_degree_requirement"
    return config.neutral, False, "missing_degree_evidence"


def industry_check(resume, job, candidate_title, config):
    """Share of the JD's professional domains that the CV also covers."""
    cv_domains = domain_set(resume.facts.domains, [candidate_title or "", *[w.position or "" for w in resume.document.work]])
    jd_domains = domain_set(job.facts.domains, [job.document.title])
    known_domain = bool(cv_domains and jd_domains and resume.facts.has("industry") and job.facts.has("industry"))
    return (100 * len(cv_domains & jd_domains) / len(jd_domains) if known_domain else config.neutral,
            known_domain, "professional_domain_coverage" if known_domain else "missing_domain_evidence")


def location_check(resume, job, config):
    """Worldwide remote 100; else remote country eligibility, country mismatch or same city."""
    cv_country = country_name(resume.facts.country)
    jd_country = country_name(job.facts.country)
    eligible = {country_name(v) for v in job.facts.eligible_countries}
    cv_city = normalize(resume.document.basics.location.city or "") if resume.document.basics.location else ""
    jd_city = normalize(job.document.location.city or "")
    if job.facts.has("location") and job.facts.remote and job.facts.worldwide_remote:
        return 100, True, "explicit_worldwide_remote"
    if resume.facts.has("location") and job.facts.has("location"):
        if job.facts.remote and eligible and cv_country:
            return (100 if cv_country in eligible else 0), True, "remote_country_eligibility"
        if not job.facts.remote and cv_country and jd_country and cv_country != jd_country:
            return 0, True, "explicit_country_mismatch"
        if not job.facts.remote and cv_city and jd_city and cv_country and jd_country:
            return (100 if cv_city == jd_city else 0), True, "onsite_city_match"
    return config.neutral, False, "missing_location_constraints"


def salary_check(job, preferences, config):
    """JD salary cap against the candidate's minimum; neutral unless the candidate gave one."""
    if preferences.mode != "explicit":
        return config.salary_neutral, False, "negotiable_default"
    comp = job.document.compensation
    cap = comp.max_monthly
    if cap is None and comp.max_annual is not None:
        cap = comp.max_annual / 12
    expected = preferences.minimum / 12 if preferences.period == "annual" else preferences.minimum
    if job.facts.has("salary") and job.facts.currency and normalize(job.facts.currency) == normalize(preferences.currency) and cap and cap > 0:
        return 100 * min(cap / expected, 1), True, "explicit_salary_comparison"
    return config.salary_neutral, False, "undisclosed_or_incomparable_salary"


def score_pair_v3(resume: ResumeInput, job: JobInput, preferences: SalaryPreference | None = None,
                  config: ScorerConfig | None = None, as_of_date: date | None = None,
                  cv_text: str | None = None) -> ScoreResultV3:
    """Score one CV against one JD on the 7 checks and combine them with ATS_WEIGHTS.
    Each check returns (score 0-100, supported, basis); an unsupported check gets the neutral value."""
    config = config or ScorerConfig(version="ats-en-v3")
    if config.version != "ats-en-v3":
        raise ValueError("The precision runtime requires ats-en-v3")
    preferences = preferences or SalaryPreference()
    if as_of_date is None:
        raise ValueError("Pass as_of_date explicitly for reproducible employment durations")
    skills = score_skills_v3(resume, job, config, cv_text)  # cv_text: only skills_policy text_and_soft reads it
    # one line per check, each finished before the next runs (as before the split, so bad input fails at the same check)
    dimensions = {}
    dimensions["skills"] = _dimension("skills", skills["score"], skills["supported"], skills["basis"], "R1-v3", resume, job)
    candidate_title = _latest_title(resume, as_of_date)
    title_role = contained_role if config.title_policy == "contained" else role
    dimensions["title"] = _dimension("title", *title_check(resume, job, candidate_title, title_role, config), "P1", resume, job)
    dimensions["experience"] = _dimension("experience", *experience_check(resume, job, as_of_date, title_role, config), "P2", resume, job)
    dimensions["education"] = _dimension("education", *education_check(resume, job, config), "R2", resume, job)
    dimensions["industry"] = _dimension("industry", *industry_check(resume, job, candidate_title, config), "R3", resume, job)
    dimensions["location"] = _dimension("location", *location_check(resume, job, config), "P3", resume, job)
    dimensions["salary"] = _dimension("salary", *salary_check(job, preferences, config), "P4", resume, job)
    unrounded = {key: value.unrounded_score for key, value in dimensions.items()}
    total = sum(ATS_WEIGHTS[key] * unrounded[key] for key in ATS_WEIGHTS)
    grade = runtime_grade(total, unrounded["skills"], unrounded["title"], config, skills)
    # Format only after the entire aggregation and grade decision.
    for value in dimensions.values():
        value.score = display_score(value.unrounded_score)
    return ScoreResultV3(
        scores=ATSDimensionalScoresV3(**{key: value.score for key, value in dimensions.items()}),
        unrounded_scores=ATSDimensionalScoresV3(**unrounded), unrounded_overall_score=total,
        overall_score=display_score(total), grade=grade,
        coverage=supported_coverage(dimensions), dimensions=dimensions,
        matched_skills=skills["matched_skills"], missing_skills=skills["missing_skills"],
        preferred_skill_coverage=skills["preferred_skill_coverage"],
        config=config, as_of_date=as_of_date.isoformat(), skills_breakdown=skills)

