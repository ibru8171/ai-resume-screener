import os
from pathlib import Path

os.environ["AI_OFFLINE"] = "1"

import pytest

from resumeai import anonymize, assess, extract_skills, rank_resumes, years_of_experience

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
JOB = (SAMPLES / "job_description_data_analyst.txt").read_text(encoding="utf-8")
RESUMES = {p.stem: p.read_text(encoding="utf-8") for p in SAMPLES.glob("resume_*.txt")}


def test_best_candidate_ranks_first():
    ranking = rank_resumes(JOB, RESUMES)
    assert ranking[0].name == "resume_ananya"
    assert ranking[0].score > ranking[-1].score
    assert all(0 <= m.score <= 100 for m in ranking)


def test_skill_extraction():
    skills = extract_skills("Built dashboards in Power BI, wrote PostgreSQL queries and used sklearn")
    assert {"Power BI", "SQL", "scikit-learn"} <= skills
    assert "Java" not in extract_skills("I know JavaScript")


def test_years_of_experience():
    assert years_of_experience("I have 6+ years of experience in sales") == 6
    assert years_of_experience("Analyst, 2018 - 2021\nLead, 2021 - 2023") == 5


def test_anonymize_removes_personal_details():
    text = anonymize(RESUMES["resume_rahul"])
    for detail in ["Rahul", "rahul.v@example.com", "555-310-2299", "Male", "29"]:
        assert detail not in text
    assert "React" in text and "2019 - 2021" in text


def test_assess_offline_returns_none():
    assert assess(JOB, RESUMES["resume_meera"]) is None


def test_requires_input():
    with pytest.raises(ValueError):
        rank_resumes("", RESUMES)
