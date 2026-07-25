"""Evidence fusion: combine classifier, VLM, and metadata signals into a
single Fake Probability Score with a transparent breakdown.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .classifier import DetectorResult
from .forensics import Finding
from .vlm import VLMResult


@dataclass
class Verdict:
    fake_probability: float                  # 0..1 fused score
    band: str                                # verdict label
    band_key: str                            # "good" | "warning" | "serious" | "critical"
    headline: str
    components: list[dict] = field(default_factory=list)  # [{source, score, weight, note}]
    hard_evidence: str | None = None         # decisive metadata finding, if any


BANDS = [
    (0.25, "LIKELY AUTHENTIC", "good",
     "Signals are consistent with a genuine photograph."),
    (0.50, "PROBABLY AUTHENTIC", "warning",
     "Leaning authentic, but some signals warrant a closer look."),
    (0.75, "SUSPICIOUS", "serious",
     "Multiple indicators point toward synthetic origin."),
    (1.01, "LIKELY AI-GENERATED", "critical",
     "The evidence strongly indicates this image was AI-generated."),
]

_META_STRENGTH_NUDGE = {"strong": 0.12, "moderate": 0.06, "weak": 0.02}


def fuse(detectors: list[DetectorResult],
         findings: list[Finding],
         vlm: VLMResult | None) -> Verdict:
    components: list[dict] = []

    # --- classifier ensemble ------------------------------------------------
    usable = [d for d in detectors if d.error is None]
    clf_score = None
    if usable:
        clf_score = sum(d.ai_probability for d in usable) / len(usable)
        components.append({
            "source": "Deepfake classifier" + ("s" if len(usable) > 1 else ""),
            "score": clf_score,
            "note": ", ".join(d.model_id.split("/")[-1] for d in usable),
        })

    # --- VLM ------------------------------------------------------------------
    vlm_score = None
    if vlm and vlm.ok:
        vlm_score = vlm.ai_probability
        components.append({
            "source": "Claude vision analysis",
            "score": vlm_score,
            "note": vlm.assessment.replace("_", " "),
        })

    # --- metadata -------------------------------------------------------------
    hard = next((f for f in findings
                 if f.direction == "ai" and f.strength == "definitive"), None)
    meta_nudge = 0.0
    for f in findings:
        if f.strength == "definitive":
            continue  # handled as hard evidence / neutral manifest
        step = _META_STRENGTH_NUDGE.get(f.strength, 0.0)
        if f.direction == "ai":
            meta_nudge += step
        elif f.direction == "real":
            meta_nudge -= step
    meta_nudge = max(-0.15, min(0.15, meta_nudge))
    if any(f.direction in ("ai", "real") for f in findings):
        components.append({
            "source": "File metadata signals",
            "score": 0.5 + meta_nudge,
            "note": "EXIF / embedded chunks",
        })

    # --- fuse ------------------------------------------------------------------
    if clf_score is not None and vlm_score is not None:
        score = 0.55 * clf_score + 0.45 * vlm_score
    elif clf_score is not None:
        score = clf_score
    elif vlm_score is not None:
        score = vlm_score
    else:
        score = 0.5
    score = max(0.0, min(1.0, score + meta_nudge))

    hard_evidence = None
    if hard:
        # A generator's own metadata is a confession — floor the score.
        score = max(score, 0.98)
        hard_evidence = hard.label

    for cutoff, band, key, headline in BANDS:
        if score < cutoff:
            return Verdict(score, band, key, headline, components, hard_evidence)
    return Verdict(score, "LIKELY AI-GENERATED", "critical",
                   BANDS[-1][3], components, hard_evidence)
