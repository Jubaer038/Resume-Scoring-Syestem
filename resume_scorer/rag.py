"""Local TF-IDF retrieval of resume and job-description evidence."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .safety import filter_instruction_lines


def _chunks(source: str, text: str, max_chars: int = 650) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    paragraph = ""
    for line in text.splitlines():
        candidate = f"{paragraph}\n{line}".strip() if paragraph else line.strip()
        if paragraph and len(candidate) > max_chars:
            chunks.append({"source": source, "text": paragraph.strip()})
            paragraph = line.strip()
        else:
            paragraph = candidate
    if paragraph:
        chunks.append({"source": source, "text": paragraph.strip()})

    split_chunks: list[dict[str, str]] = []
    for chunk in chunks:
        for offset in range(0, len(chunk["text"]), max_chars):
            text_part = chunk["text"][offset : offset + max_chars].strip()
            if text_part:
                split_chunks.append({"source": source, "text": text_part})
    return split_chunks


def _safe_excerpt(text: str) -> str:
    return filter_instruction_lines(text).strip()


def retrieve_evidence(resume: str, jd: str, query: str, top_k: int = 6) -> list[dict[str, str]]:
    """Retrieve relevant source chunks locally; directive-like lines are excluded."""
    chunks = _chunks("resume", resume) + _chunks("job_description", jd)
    if not chunks:
        return []
    documents = [chunk["text"] for chunk in chunks]
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(documents + [query])
        similarities = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    except ValueError:
        return []

    ranked = sorted(range(len(chunks)), key=lambda index: (-float(similarities[index]), index))
    evidence: list[dict[str, str]] = []
    for index in ranked:
        excerpt = _safe_excerpt(chunks[index]["text"])
        if excerpt:
            evidence.append({"source": chunks[index]["source"], "text": excerpt})
        if len(evidence) >= top_k:
            break
    return evidence