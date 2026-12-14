# 🧑‍💼 AI Resume Screener

> Ranks candidates against a job description with transparent scoring, blind screening, and AI-written strengths, gaps and interview questions.

[![tests](https://github.com/ibru8171/ai-resume-screener/actions/workflows/tests.yml/badge.svg)](https://github.com/ibru8171/ai-resume-screener/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Claude](https://img.shields.io/badge/LLM-Claude-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

![🧑‍💼 AI Resume Screener screenshot](docs/screenshot.png)

## The problem it solves

Recruiters receive hundreds of resumes per role and spend seconds on each, which is slow and prone
to bias. This tool ranks every resume with a transparent score, hides personal details, and prepares
a structured assessment and interview questions for the human reviewer.

## Features

- Upload many resumes (**.txt / .pdf**) at once; a sample job and 3 fictional resumes are included.
- **Transparent score** = 50% required-skill coverage + 30% text similarity + 20% experience fit.
- **Matched and missing skills** from a 55+ skill vocabulary (tech, business, healthcare, education).
- **Experience** from stated years or date ranges, plus the highest degree.
- **Blind screening**: hides names, emails, phone numbers, links, age, gender and other personal details, and neutralises pronouns.
- **Claude assessment**: fit score, recommendation, strengths, gaps and interview questions, computed only on the **anonymised** resume.
- Download the shortlist as CSV.

## How it works

```
JD ──► required skills + required years
resumes ──► skills, years, degree ──► coverage + TF-IDF cosine + experience fit ──► score & rank
          └─► anonymiser ──► Claude structured assessment (strengths, gaps, questions)
```

## Quick start

```bash
git clone https://github.com/ibru8171/ai-resume-screener.git
cd ai-resume-screener
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. **It works without any API key**: the machine-learning
and rule-based parts run fully offline.

### Turn on the Claude features (optional)

With Claude enabled, each candidate gets a structured, evidence-based assessment and tailored interview questions.

Sign in once with the Anthropic CLI (`ant auth login`), **or** set an API key from
https://console.anthropic.com:

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-5` | Claude model to use |
| `CLAUDE_EFFORT` | `medium` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` |
| `AI_OFFLINE` | unset | Set to `1` to force offline mode |

If Claude declines a request, the API retries it automatically on a fallback model (server-side
fallback). If Claude is unreachable, the app falls back to its built-in logic, so it never breaks.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
resumeai/
  screener.py  skills, experience, anonymiser, ranking, Claude assessment
  llm.py       Claude helper with offline fallback
samples/       fictional job description + resumes
app.py         Streamlit UI
tests/         pytest suite
```

## Fair use and limitations

- The score supports human reviewers. **Do not auto-reject candidates** based on it.
- Hiring tools may be regulated in your region (for example NYC Local Law 144 or the EU AI Act).
  Audit outcomes across candidate groups before production use.
- Skill matching is keyword-based; extend `SKILLS` in `resumeai/screener.py` for your domain.

## License

MIT. See [LICENSE](LICENSE).
