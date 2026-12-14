"""Streamlit app: rank resumes against a job description, with blind screening."""
from pathlib import Path

import pandas as pd
import streamlit as st

from resumeai import anonymize, assess, rank_resumes
from resumeai.llm import llm_available

SAMPLES = Path(__file__).parent / "samples"

st.set_page_config(page_title="AI Resume Screener", page_icon="🧑‍💼", layout="wide")
st.title("🧑‍💼 AI Resume Screener")
st.caption("Ranks candidates against a job description and explains the fit. "
           "Supports human reviewers - never auto-reject candidates based on the score alone.")


def read_file(upload) -> str:
    if upload.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(upload).pages)
    return upload.read().decode("utf-8", errors="ignore")


with st.sidebar:
    st.write("Claude assessments: " + ("✅ on" if llm_available() else "⚪ off (scoring only)"))
    blind = st.checkbox("Blind screening (hide names & personal details)", value=True)
    use_samples = st.checkbox("Load sample job + resumes", value=True)

jd_default = (SAMPLES / "job_description_data_analyst.txt").read_text(encoding="utf-8") if use_samples else ""
job = st.text_area("Job description", jd_default, height=220)
uploads = st.file_uploader("Resumes (.txt or .pdf)", type=["txt", "pdf"], accept_multiple_files=True)

resumes = {u.name: read_file(u) for u in uploads or []}
if use_samples and not resumes:
    resumes = {p.stem: p.read_text(encoding="utf-8") for p in sorted(SAMPLES.glob("resume_*.txt"))}

if job.strip() and resumes:
    matches = rank_resumes(job, resumes)
    labels = {m.name: (f"Candidate {i}" if blind else m.name) for i, m in enumerate(matches, 1)}
    table = pd.DataFrame([{
        "Candidate": labels[m.name], "Score": m.score, "Skill coverage": f"{m.skill_coverage:.0%}",
        "Years": m.years, "Degree": m.degree, "Matched skills": ", ".join(m.matched_skills),
        "Missing skills": ", ".join(m.missing_skills),
    } for m in matches])
    st.subheader("Ranking")
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download shortlist (CSV)", table.to_csv(index=False), "shortlist.csv")
    st.caption("Score = 50% required-skill coverage + 30% text similarity + 20% experience fit.")

    st.subheader("Candidate details")
    chosen = st.selectbox("Candidate", [m.name for m in matches], format_func=lambda n: labels[n])
    text = resumes[chosen]
    left, right = st.columns(2)
    with left:
        st.text_area("Resume" + (" (anonymised)" if blind else ""), anonymize(text) if blind else text, height=400)
    with right:
        if st.button("Get AI assessment", type="primary", disabled=not llm_available()):
            with st.spinner("Assessing (anonymised resume sent to Claude)..."):
                result = assess(job, text)
            if result is None:
                st.warning("Claude is unavailable right now; use the score breakdown on the left.")
            else:
                st.metric("Fit score", result.fit_score, result.recommendation)
                st.write(result.summary)
                st.markdown("**Strengths**\n" + "\n".join(f"- {s}" for s in result.strengths))
                st.markdown("**Gaps**\n" + "\n".join(f"- {g}" for g in result.gaps))
                st.markdown("**Interview questions**\n" + "\n".join(f"1. {q}" for q in result.interview_questions))
        if not llm_available():
            st.info("Set up Claude credentials to get strengths, gaps and interview questions per candidate.")
else:
    st.info("Add a job description and at least one resume to start.")
