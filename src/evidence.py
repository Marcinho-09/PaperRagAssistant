"""Evidence sufficiency and agreement/conflict helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def assess_sufficiency(
    evidence: list[dict[str, Any]],
    min_top_score: float = 0.25,
    min_evidence_count: int = 2,
) -> dict[str, Any]:
    """Use simple retrieval heuristics to flag weak evidence."""
    if not evidence:
        return {
            "is_sufficient": False,
            "warning": "No supporting evidence was retrieved.",
            "top_score": 0.0,
        }

    top_score = max(item.get("score", 0.0) for item in evidence)
    enough_count = len(evidence) >= min_evidence_count
    sufficient = top_score >= min_top_score and enough_count

    warning = ""
    if not sufficient:
        warning = (
            "Evidence may be insufficient. The retrieved passages are sparse or weakly "
            "matched, so the answer should be treated cautiously."
        )

    return {
        "is_sufficient": sufficient,
        "warning": warning,
        "top_score": top_score,
        "evidence_count": len(evidence),
    }


def group_evidence_by_paper(evidence: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group retrieved chunks by paper title."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evidence:
        grouped[item.get("paper_title", "Unknown paper")].append(item)
    return dict(grouped)


def summarize_source_papers(evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return unique paper/source pairs for display."""
    seen: set[str] = set()
    papers: list[dict[str, str]] = []
    for item in evidence:
        key = item.get("paper_id", "")
        if key in seen:
            continue
        seen.add(key)
        papers.append(
            {
                "paper_id": item.get("paper_id", ""),
                "paper_title": item.get("paper_title", "Unknown paper"),
                "source_file": item.get("source_file", ""),
            }
        )
    return papers


def heuristic_agreement_conflict(evidence: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Lightweight agreement/conflict signal based on language cues in evidence."""
    agreement_terms = ("consistent with", "similarly", "also", "both", "agree", "supports")
    conflict_terms = ("however", "whereas", "contrary", "conflict", "in contrast", "differs")

    agreement: list[str] = []
    conflict: list[str] = []
    for item in evidence:
        text = item.get("text", "")
        lower = text.lower()
        citation = f"{item.get('paper_title', 'Unknown paper')} - {item.get('section_title', 'Unknown')}"
        if any(term in lower for term in agreement_terms):
            agreement.append(f"Possible agreement signal in {citation}")
        if any(term in lower for term in conflict_terms):
            conflict.append(f"Possible conflict/contrast signal in {citation}")

    if not agreement:
        agreement.append("No explicit agreement cue was detected by the heuristic.")
    if not conflict:
        conflict.append("No explicit conflict cue was detected by the heuristic.")
    return {"agreement_points": agreement[:5], "conflict_points": conflict[:5]}
