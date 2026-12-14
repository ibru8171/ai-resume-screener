"""Resume screening: skill matching, text similarity and experience fit, plus Claude assessment."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .llm import generate_structured

# canonical skill -> regex of ways it is written
SKILLS: dict[str, str] = {
    # data & software
    "Python": r"python", "SQL": r"sql|mysql|postgres(?:ql)?|t-sql", "Excel": r"excel|spreadsheets?",
    "Power BI": r"power ?bi", "Tableau": r"tableau", "Statistics": r"statistic(?:s|al)",
    "Machine Learning": r"machine learning|\bml\b", "Deep Learning": r"deep learning|neural networks?",
    "Pandas": r"pandas", "NumPy": r"numpy", "scikit-learn": r"scikit-learn|sklearn",
    "TensorFlow": r"tensorflow|keras", "PyTorch": r"pytorch", "NLP": r"\bnlp\b|natural language processing",
    "Data Visualization": r"data visuali[sz]ation|dashboards?", "ETL": r"\betl\b|data pipelines?",
    "Java": r"\bjava\b", "JavaScript": r"javascript|\bjs\b", "TypeScript": r"typescript",
    "React": r"react(?:\.js)?", "Node.js": r"node(?:\.js)?", "HTML/CSS": r"\bhtml\b|\bcss\b",
    "C#": r"c#|\.net", "C++": r"c\+\+", "Go": r"\bgolang\b|\bgo\b(?= developer| programming)",
    "REST APIs": r"rest(?:ful)? apis?|\bapis?\b", "Git": r"\bgit\b|github|gitlab",
    "Docker": r"docker|containers?", "Kubernetes": r"kubernetes|\bk8s\b", "AWS": r"\baws\b|amazon web services",
    "Azure": r"azure", "GCP": r"\bgcp\b|google cloud", "Linux": r"linux|unix", "CI/CD": r"ci/cd|jenkins|github actions",
    "Spark": r"spark|pyspark", "Airflow": r"airflow", "Snowflake": r"snowflake", "MongoDB": r"mongo(?:db)?",
    # business
    "Project Management": r"project management|\bpmp\b", "Agile/Scrum": r"agile|scrum|kanban",
    "Stakeholder Management": r"stakeholders?", "Communication": r"communication|presentation skills?",
    "Leadership": r"leadership skills|led a team|team lead(?:er)?|managed a team|people management", "Sales": r"\bsales\b|business development",
    "Marketing": r"marketing|seo|sem\b|campaigns?", "Financial Analysis": r"financial (?:analysis|modell?ing)|budgeting",
    "Accounting": r"accounting|tally|gst|bookkeeping", "Customer Service": r"customer (?:service|support|success)",
    "CRM": r"\bcrm\b|salesforce|hubspot", "A/B Testing": r"a/b test(?:ing)?|experimentation",
    # healthcare & education
    "Patient Care": r"patient care", "EMR/EHR": r"\bemr\b|\behr\b|electronic (?:medical|health) records?",
    "Clinical Research": r"clinical (?:research|trials?)", "Teaching": r"teaching|lesson plans?|classroom",
    "Curriculum Design": r"curriculum", "Counselling": r"counsel(?:l)?ing",
}

_DEGREES = {
    "PhD": r"\bph\.?d\b|doctorate", "Master's": r"\bmaster'?s\b|\bm\.?s\.?c?\b|\bmba\b|\bm\.?tech\b|\bm\.?a\.\b",
    "Bachelor's": r"\bbachelor'?s?\b|\bb\.?s\.?c?\b|\bb\.?tech\b|\bb\.?e\.?\b|\bb\.?com\b|\bbca\b|\bb\.?a\.\b",
}


def extract_skills(text: str) -> set[str]:
    lowered = text.lower()
    return {skill for skill, pattern in SKILLS.items() if re.search(rf"(?<![\w]){pattern}(?![\w])", lowered)}


def required_years(job_description: str) -> float:
    match = re.search(r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?years?", job_description, re.I)
    return float(match.group(1)) if match else 0.0


def years_of_experience(resume: str) -> float:
    """Explicit 'N years' statements, else the sum of date ranges like '2019 - Present'."""
    stated = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*years? (?:of )?(?:experience|exp)", resume, re.I)]
    if stated:
        return max(stated)
    total = 0.0
    this_year = date.today().year
    for start, end in re.findall(r"\b((?:19|20)\d{2})\s*(?:-|–|to)\s*((?:19|20)\d{2}|present|current|now)\b", resume, re.I):
        end_year = this_year if not end[0].isdigit() else int(end)
        total += max(0, end_year - int(start))
    return float(total)


def highest_degree(text: str) -> str:
    for degree, pattern in _DEGREES.items():
        if re.search(pattern, text, re.I):
            return degree
    return "Not stated"


_PII = [
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"),
    (r"(?<![\w.])(?:\+?\d{1,3}[\s-]?)?(?:\(\d{3}\)|\d{3,5})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?![\w.])", "[PHONE]"),
    (r"https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+", "[LINK]"),
    (r"(?im)^\s*(?:address|location|dob|date of birth|age|gender|marital status|nationality|religion)\s*:.*$",
     "[PERSONAL DETAIL REMOVED]"),
]

_NEUTRAL = {"he": "they", "she": "they", "him": "them", "her": "their", "his": "their", "hers": "theirs"}


def anonymize(resume: str) -> str:
    """Blind-screening view: drops the first line (usually the name) and personal details."""
    lines = resume.strip().splitlines()
    text = "\n".join(["[CANDIDATE]"] + lines[1:]) if lines else ""
    for pattern, replacement in _PII:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"(?i)\b(?:mr|mrs|ms|miss)\b\.?\s*", "", text)
    return re.sub(r"(?i)\b(he|she|him|her|his|hers)\b", lambda m: _NEUTRAL[m.group(1).lower()], text)


@dataclass
class Match:
    name: str
    score: float
    skill_coverage: float
    similarity: float
    experience_fit: float
    years: float
    degree: str
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)


def rank_resumes(job_description: str, resumes: dict[str, str]) -> list[Match]:
    """Score every resume against the job description (0-100), best first.

    score = 50% required-skill coverage + 30% text similarity + 20% experience fit.
    """
    if not job_description.strip() or not resumes:
        raise ValueError("Provide a job description and at least one resume.")
    wanted = extract_skills(job_description)
    need_years = required_years(job_description)
    names = list(resumes)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([job_description] + [resumes[n] for n in names])
    similarities = cosine_similarity(matrix[0], matrix[1:])[0]

    matches = []
    for name, similarity in zip(names, similarities):
        text = resumes[name]
        have = extract_skills(text)
        coverage = len(wanted & have) / len(wanted) if wanted else 0.0
        years = years_of_experience(text)
        exp_fit = min(years / need_years, 1.0) if need_years else 1.0
        sim = min(float(similarity) / 0.4, 1.0)  # resumes rarely exceed ~0.4 cosine with a JD
        score = 100 * (0.5 * coverage + 0.3 * sim + 0.2 * exp_fit)
        matches.append(Match(name, round(score, 1), round(coverage, 2), round(sim, 2), round(exp_fit, 2),
                             years, highest_degree(text), sorted(wanted & have), sorted(wanted - have)))
    return sorted(matches, key=lambda m: -m.score)


class Assessment(BaseModel):
    fit_score: int = Field(description="0-100 overall fit for the role")
    recommendation: Literal["strong yes", "yes", "maybe", "no"]
    summary: str = Field(description="2-3 sentence summary of fit")
    strengths: list[str]
    gaps: list[str]
    interview_questions: list[str] = Field(description="4-5 questions to probe gaps and verify claims")


SYSTEM_PROMPT = """You are a fair, experienced technical recruiter. Assess how well an anonymised
resume fits a job description. Judge only job-relevant evidence: skills, experience, outcomes,
education where the job requires it. Ignore and never infer age, gender, ethnicity, religion,
nationality, disability or family status. Be specific and cite evidence from the resume.
Your assessment supports a human reviewer; it is not a hiring decision."""


def assess(job_description: str, resume: str) -> Assessment | None:
    """Claude assessment of an anonymised resume, or None when Claude is unavailable."""
    prompt = (f"<job_description>\n{job_description}\n</job_description>\n\n"
              f"<resume>\n{anonymize(resume)}\n</resume>")
    return generate_structured(SYSTEM_PROMPT, prompt, Assessment, max_tokens=4000)
