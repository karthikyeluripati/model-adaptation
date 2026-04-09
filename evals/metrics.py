"""
Evaluation metrics.

  - exact_match          : case-insensitive, normalised string equality
  - rouge                : ROUGE-L F1 (via `rouge-score`)
  - semantic_similarity  : cosine similarity of TF-IDF vectors (no GPU needed)
  - latency              : passed through from model timing

All functions accept either a single pair or two parallel lists.
"""

from __future__ import annotations

import re
import string
from typing import List, Union

from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


def _normalise(text: str) -> str:
    """Lower-case, strip punctuation and extra whitespace."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------


def compute_exact_match(
    predictions: List[str], references: List[str]
) -> dict:
    """
    Compute exact-match accuracy over a list of prediction/reference pairs.

    Returns
    -------
    {
        "exact_match": float,          # 0..1
        "per_example": List[bool],
    }
    """
    assert len(predictions) == len(references)
    matches = [
        _normalise(p) == _normalise(r)
        for p, r in zip(predictions, references)
    ]
    return {
        "exact_match": sum(matches) / len(matches) if matches else 0.0,
        "per_example": matches,
    }


# ---------------------------------------------------------------------------
# ROUGE-L
# ---------------------------------------------------------------------------


def compute_rouge(
    predictions: List[str], references: List[str]
) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.

    Returns
    -------
    {
        "rouge1": float,
        "rouge2": float,
        "rougeL": float,
        "per_example": List[dict],
    }
    """
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    r1_scores, r2_scores, rL_scores, per_example = [], [], [], []
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        r1_scores.append(scores["rouge1"].fmeasure)
        r2_scores.append(scores["rouge2"].fmeasure)
        rL_scores.append(scores["rougeL"].fmeasure)
        per_example.append(
            {
                "rouge1": scores["rouge1"].fmeasure,
                "rouge2": scores["rouge2"].fmeasure,
                "rougeL": scores["rougeL"].fmeasure,
            }
        )

    def _mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    return {
        "rouge1": _mean(r1_scores),
        "rouge2": _mean(r2_scores),
        "rougeL": _mean(rL_scores),
        "per_example": per_example,
    }


# ---------------------------------------------------------------------------
# Semantic similarity (TF-IDF cosine — no GPU, no large model download)
# ---------------------------------------------------------------------------


def compute_semantic_similarity(
    predictions: List[str], references: List[str]
) -> dict:
    """
    Compute TF-IDF cosine similarity between each prediction and reference.

    Lightweight proxy for semantic similarity — no external model needed.

    Returns
    -------
    {
        "semantic_similarity": float,   # mean cosine sim, 0..1
        "per_example": List[float],
    }
    """
    sims = []
    for pred, ref in zip(predictions, references):
        if not pred.strip() or not ref.strip():
            sims.append(0.0)
            continue
        try:
            vec = TfidfVectorizer().fit_transform([pred, ref])
            sim = float(cosine_similarity(vec[0], vec[1])[0][0])
        except Exception:
            sim = 0.0
        sims.append(sim)

    return {
        "semantic_similarity": sum(sims) / len(sims) if sims else 0.0,
        "per_example": sims,
    }


# ---------------------------------------------------------------------------
# Aggregate helper
# ---------------------------------------------------------------------------


def compute_all_metrics(
    predictions: List[str],
    references: List[str],
    latencies: List[float],
) -> dict:
    """Run all metrics and return a combined results dict."""
    em = compute_exact_match(predictions, references)
    rouge = compute_rouge(predictions, references)
    sem = compute_semantic_similarity(predictions, references)

    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    p50 = sorted(latencies)[len(latencies) // 2] if latencies else 0.0
    p95 = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0

    return {
        "exact_match": em["exact_match"],
        "rouge1": rouge["rouge1"],
        "rouge2": rouge["rouge2"],
        "rougeL": rouge["rougeL"],
        "semantic_similarity": sem["semantic_similarity"],
        "latency_mean_s": round(avg_latency, 4),
        "latency_p50_s": round(p50, 4),
        "latency_p95_s": round(p95, 4),
        "num_examples": len(predictions),
        # Per-example detail for error analysis
        "_per_example_exact_match": em["per_example"],
        "_per_example_rouge": rouge["per_example"],
        "_per_example_similarity": sem["per_example"],
        "_per_example_latency": [round(l, 4) for l in latencies],
    }
