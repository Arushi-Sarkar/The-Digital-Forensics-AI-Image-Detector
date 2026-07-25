"""ML Model 1: pre-trained Hugging Face AI-image detectors.

Each detector is an image-classification model fine-tuned to separate
AI-generated images (Stable Diffusion / SDXL / Midjourney artifacts)
from real photographs. Labels differ between models, so scores are
normalized to a single "AI probability" in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from PIL import Image

# Curated free models. Key = HF repo id.
AVAILABLE_MODELS: dict[str, dict] = {
    "Organika/sdxl-detector": {
        "short": "SDXL Detector (Swin)",
        "blurb": "Swin transformer fine-tuned on SDXL vs. real photos. "
                 "Strong on modern diffusion output.",
    },
    "umm-maybe/AI-image-detector": {
        "short": "AI Image Detector (Swin)",
        "blurb": "Popular general-purpose detector trained on 2022-era "
                 "generators. Good second opinion for older fakes.",
    },
    "Ateeqq/ai-vs-human-image-detector": {
        "short": "AI vs Human (SigLIP)",
        "blurb": "SigLIP-based detector trained on a broad AI vs. human "
                 "photo corpus.",
    },
}

DEFAULT_MODELS = ["Organika/sdxl-detector"]

# Substrings that mark a label as the "AI-generated" class.
_AI_LABEL_HINTS = ("artificial", "ai", "fake", "deepfake", "generated", "synthetic")
_REAL_LABEL_HINTS = ("human", "real", "hum", "authentic", "photo")


@dataclass
class DetectorResult:
    model_id: str
    ai_probability: float          # 0..1, probability the image is AI-generated
    raw_scores: dict[str, float] = field(default_factory=dict)
    error: str | None = None


def _is_ai_label(label: str) -> bool | None:
    """True if label names the AI class, False for the real class, None if unknown."""
    low = label.lower()
    # Check real hints first: "hum" is a prefix of nothing AI-ish, but "ai"
    # appears inside many words, so exact-ish matching matters.
    for hint in _AI_LABEL_HINTS:
        if hint == low or low.startswith(hint) or f"{hint}" in low.split("_") or hint in low:
            # Guard against 'ai' matching inside e.g. 'portrait'
            if hint == "ai" and "ai" != low and not low.startswith("ai"):
                continue
            return True
    for hint in _REAL_LABEL_HINTS:
        if hint in low:
            return False
    return None


@lru_cache(maxsize=4)
def load_detector(model_id: str):
    """Load (and memoize) an HF image-classification pipeline on CPU."""
    from transformers import pipeline  # deferred: heavy import
    return pipeline("image-classification", model=model_id, device=-1)


def run_detector(model_id: str, image: Image.Image) -> DetectorResult:
    """Run one detector and normalize its output to an AI probability."""
    try:
        pipe = load_detector(model_id)
        rgb = image.convert("RGB")
        preds = pipe(rgb, top_k=None) or []
        raw = {p["label"]: float(p["score"]) for p in preds}

        ai_score, real_score = None, None
        for label, score in raw.items():
            kind = _is_ai_label(label)
            if kind is True and ai_score is None:
                ai_score = score
            elif kind is False and real_score is None:
                real_score = score

        if ai_score is None and real_score is not None:
            ai_score = 1.0 - real_score
        if ai_score is None:
            return DetectorResult(model_id, 0.5, raw,
                                  error=f"Could not interpret labels: {list(raw)}")
        return DetectorResult(model_id, max(0.0, min(1.0, ai_score)), raw)
    except Exception as exc:  # surface load/inference failures to the UI
        return DetectorResult(model_id, 0.5, {}, error=str(exc))


def run_ensemble(model_ids: list[str], image: Image.Image) -> list[DetectorResult]:
    return [run_detector(m, image) for m in model_ids]
