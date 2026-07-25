"""ML Model 2: vision-language forensic analysis with Claude.

Sends the image to Claude (claude-opus-4-8) with a digital-forensics
system prompt and a strict JSON schema, so the response is a structured
report of specific visual anomalies (garbled text, impossible lighting,
anatomy errors, texture artifacts...) instead of free prose.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field

from PIL import Image

VLM_MODEL = "claude-opus-4-8"
_MAX_SIDE = 1568  # plenty of detail without burning image tokens

_SYSTEM = (
    "You are a senior digital-forensics examiner specializing in detecting "
    "AI-generated and manipulated imagery. Analyze the supplied image for "
    "the telltale artifacts of generative models (diffusion models, GANs) "
    "and of manual manipulation.\n\n"
    "Inspect systematically: (1) text and typography anywhere in the frame — "
    "signs, labels, logos; (2) hands, teeth, eyes, ears, hair boundaries and "
    "other anatomy; (3) lighting direction vs. cast shadows and reflections; "
    "(4) geometry — perspective lines, repeated patterns, object continuity "
    "behind occlusions; (5) surface texture — skin smoothness, fabric weave, "
    "background 'dream blur'; (6) physical plausibility of objects and "
    "scene. Cite CONCRETE, LOCATED observations (e.g. 'the storefront sign "
    "top-right reads as gibberish glyphs'), never generic statements. If the "
    "image looks like a genuine photograph, say so and cite the authenticity "
    "cues you see. Be calibrated: uncertainty is an acceptable answer."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "assessment": {
            "type": "string",
            "enum": ["likely_ai_generated", "possibly_ai_generated",
                     "uncertain", "possibly_authentic", "likely_authentic"],
        },
        "ai_probability": {
            "type": "integer",
            "description": "Calibrated probability 0-100 that the image is AI-generated.",
        },
        "summary": {
            "type": "string",
            "description": "2-3 sentence expert summary of the overall verdict.",
        },
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["text_and_typography", "anatomy", "lighting_and_shadows",
                                 "geometry_and_perspective", "texture_and_detail",
                                 "physical_plausibility", "authenticity_cue", "other"],
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["smoking_gun", "strong", "moderate", "minor"],
                    },
                    "location": {
                        "type": "string",
                        "description": "Where in the frame, e.g. 'upper-left background sign'.",
                    },
                    "observation": {
                        "type": "string",
                        "description": "The specific anomaly or authenticity cue observed.",
                    },
                },
                "required": ["category", "severity", "location", "observation"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["assessment", "ai_probability", "summary", "findings"],
    "additionalProperties": False,
}


@dataclass
class VLMResult:
    ok: bool
    assessment: str = "uncertain"
    ai_probability: float = 0.5     # normalized 0..1
    summary: str = ""
    findings: list[dict] = field(default_factory=list)
    error: str | None = None
    model: str = VLM_MODEL


def _encode_image(image: Image.Image) -> tuple[str, str]:
    """Downscale and JPEG-encode for the API. Returns (b64, media_type)."""
    img = image.convert("RGB")
    if max(img.size) > _MAX_SIDE:
        img.thumbnail((_MAX_SIDE, _MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8"), "image/jpeg"


def analyze_image(image: Image.Image, api_key: str | None = None) -> VLMResult:
    """Run the Claude forensic pass. Returns a VLMResult (never raises)."""
    import anthropic

    try:
        client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        b64, media_type = _encode_image(image)

        response = client.messages.create(
            model=VLM_MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image",
                     "source": {"type": "base64", "media_type": media_type, "data": b64}},
                    {"type": "text",
                     "text": "Perform a full forensic examination of this image "
                             "and report your structured findings."},
                ],
            }],
        )

        if response.stop_reason == "refusal":
            return VLMResult(ok=False, error="The model declined to analyze this image.")

        text = next((b.text for b in response.content if b.type == "text"), None)
        if not text:
            return VLMResult(ok=False, error="Empty response from the model.")
        data = json.loads(text)
        return VLMResult(
            ok=True,
            assessment=data.get("assessment", "uncertain"),
            ai_probability=max(0.0, min(1.0, float(data.get("ai_probability", 50)) / 100.0)),
            summary=data.get("summary", ""),
            findings=data.get("findings", []),
        )
    except anthropic.AuthenticationError:
        return VLMResult(ok=False, error="Invalid Anthropic API key. Check the key in the sidebar.")
    except anthropic.RateLimitError:
        return VLMResult(ok=False, error="Rate limited by the Anthropic API — try again shortly.")
    except anthropic.APIStatusError as exc:
        return VLMResult(ok=False, error=f"Anthropic API error {exc.status_code}: {exc.message}")
    except anthropic.APIConnectionError:
        return VLMResult(ok=False, error="Could not reach the Anthropic API (network error).")
    except Exception as exc:
        return VLMResult(ok=False, error=f"VLM analysis failed: {exc}")
