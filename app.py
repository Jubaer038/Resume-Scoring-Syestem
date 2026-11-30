from __future__ import annotations

import json
import os
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from resume_scorer.core import score_resume
from resume_scorer.llm import generate_suggestions
from resume_scorer.rag import retrieve_evidence

load_dotenv()


st.set_page_config(page_title="ResumeFit | ATS Review", page_icon="📄", layout="wide")
st.markdown(
    """
    <style>
    :root { --ink: #17201d; --muted: #64736c; --green: #17795c; --mint: #e8f4ed; --line: #dce5df; }
    html, body, [class*="css"] { font-family: 'Trebuchet MS', sans-serif; color: var(--ink); }
    h1, h2, h3 { font-family: Georgia, serif; letter-spacing: 0; }
    .stApp { background: linear-gradient(135deg, #f8faf7 0%, #eff6f0 55%, #f5f7f2 100%); }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 4rem; }
    .eyebrow { color: var(--green); font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; }
    .intro { color: var(--muted); font-size: 1.02rem; max-width: 720px; }
    div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 1rem 1.15rem; }
    div[data-testid="stMetricValue"] { color: var(--green); font-family: 'Space Grotesk', sans-serif; }
    div.stButton > button[kind="primary"] { background: var(--green); border-color: var(--green); }
    section[data-testid="stSidebar"] { background: #f0f5ef; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _read_secret() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def _extract_resume(uploaded_file) -> str:
    data = uploaded_file.getvalue()
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("File is larger than the 20 MB limit.")
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else ""
    if suffix == "pdf":
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("This PDF is password-protected. Paste readable text instead.")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ValueError:
            raise
        except Exception as error:
            raise ValueError("Could not read this PDF. Try another PDF or paste the extracted text.") from error
        if not text.strip():
            raise ValueError("No readable text was found in the PDF. It may be a scanned image; use OCR and paste its text.")
        return text
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Could not decode this file as UTF-8 text. Paste readable text instead.") from error


def _render_results(result: dict) -> None:
    st.divider()
    score_col, role_col, alignment_col = st.columns([1.2, 1, 1])
    score_col.metric("ATS compatibility", f"{result['ats_score']} / 100")
    role_col.metric("Target role", result["target_role"] or "Not identified")
    alignment_col.metric("Keyword alignment", f"{result['role_alignment_percent']}%")
    if result["role_mismatch"]:
        st.warning("Low role alignment detected. Review the target role and the evidence below before relying on this score.")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Score breakdown")
        st.bar_chart(result["score_breakdown"], horizontal=True, x_label="Score (0-100)")
    with right:
        st.subheader("Skills")
        st.markdown("**Matched**")
        st.write(", ".join(result["matched_skills"]) if result["matched_skills"] else "No catalog skills matched.")
        st.markdown("**Missing from resume**")
        st.write(", ".join(result["missing_skills"]) if result["missing_skills"] else "No recognized JD skills are missing.")

    for note in result["notes"]:
        st.info(note)
    st.subheader("Actionable suggestions")
    for suggestion in result["suggestions"]:
        st.markdown(f"- {suggestion}")

    st.download_button(
        "Download structured JSON",
        data=json.dumps(result, indent=2, ensure_ascii=False),
        file_name="resume_score.json",
        mime="application/json",
        use_container_width=False,
    )
    with st.expander("View complete JSON result"):
        st.json(result)
    if result.get("rag_evidence"):
        with st.expander("Inspect retrieved evidence"):
            for item in result["rag_evidence"]:
                st.caption(item["source"].replace("_", " ").title())
                st.write(item["text"])


st.markdown('<div class="eyebrow">ResumeFit · Evidence-based review</div>', unsafe_allow_html=True)
st.title("Resume and job description matcher")
st.markdown(
    '<p class="intro">Get a repeatable ATS-style score, skill gaps, and role-specific suggestions. '
    'The score is calculated by fixed local rules; Groq cannot change it.</p>',
    unsafe_allow_html=True,
)
st.caption("Your documents are processed for this session and are not saved by this app.")

with st.sidebar:
    st.header("Scoring method")
    st.write("Skills 45% · Experience 25% · Projects 20% · Structure 10%")
    st.write("RAG retrieves relevant resume/JD passages locally with TF-IDF.")
    st.write("Groq is optional and only enriches suggestions; scores are calculated locally.")

resume_col, jd_col = st.columns(2, gap="large")
with resume_col:
    st.subheader("1. Candidate resume")
    uploaded_file = st.file_uploader("Upload PDF, TXT, or Markdown", type=["pdf", "txt", "md"])
    resume_input = st.text_area("Or paste resume text", height=260, placeholder="Paste readable resume text here...")
with jd_col:
    st.subheader("2. Job description")
    jd_input = st.text_area("Paste the full job description", height=345, placeholder="Include role, requirements, responsibilities, and preferred skills...")

groq_key = _read_secret()
use_groq = st.checkbox("Use Groq to enrich suggestions", value=bool(groq_key), disabled=not groq_key)
if not groq_key:
    st.caption("Groq is not configured. Local scoring and suggestions work without an API key.")
elif use_groq:
    st.caption("When you score this resume, retrieved resume/JD excerpts will be sent to the Groq API for suggestion enrichment.")

if st.button("Score resume", type="primary", use_container_width=True):
    try:
        resume_text = _extract_resume(uploaded_file) if uploaded_file else resume_input
        result = score_resume(resume_text, jd_input)
        evidence = retrieve_evidence(
            resume_text,
            jd_input,
            " ".join([jd_input, *result["matched_skills"], *result["missing_skills"]]),
        )
        result["rag_evidence"] = evidence
        result["llm_suggestions"] = []
        if use_groq:
            with st.spinner("Generating evidence-grounded suggestions with Groq..."):
                extra = generate_suggestions(groq_key, evidence, result)
            result["llm_suggestions"] = extra
            result["suggestions"] = list(dict.fromkeys(result["suggestions"] + extra))
        st.session_state["result"] = result
    except ValueError as error:
        st.session_state.pop("result", None)
        st.error(str(error))
    except Exception:
        st.session_state.pop("result", None)
        st.error("Could not score this input. Check the resume and job description, then try again.")

if "result" in st.session_state:
    _render_results(st.session_state["result"])