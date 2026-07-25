"""Classical digital forensics: metadata inspection, ELA, FFT spectrum.

These signals need no ML model and run instantly. Metadata can be
*decisive* (a Stable Diffusion parameters block is a confession), while
ELA / FFT are supporting visual evidence an examiner reads by eye.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ExifTags


@dataclass
class Finding:
    label: str            # short name, e.g. "Stable Diffusion parameters block"
    detail: str           # human explanation / the evidence itself
    direction: str        # "ai" | "real" | "neutral"
    strength: str         # "definitive" | "strong" | "moderate" | "weak"


# Byte markers of known generators / provenance standards.
_GENERATOR_BYTE_MARKERS: list[tuple[bytes, str]] = [
    (b"Stable Diffusion", "Stable Diffusion"),
    (b"stable-diffusion", "Stable Diffusion"),
    (b"Midjourney", "Midjourney"),
    (b"midjourney", "Midjourney"),
    (b"DALL-E", "DALL-E"),
    (b"DALL\xc2\xb7E", "DALL-E"),
    (b"Adobe Firefly", "Adobe Firefly"),
    (b"Leonardo.Ai", "Leonardo.Ai"),
    (b"NovelAI", "NovelAI"),
    (b"InvokeAI", "InvokeAI"),
    (b"ComfyUI", "ComfyUI"),
    (b"trainedAlgorithmicMedia", "XMP digital-source-type: trained algorithmic media"),
    (b"compositeWithTrainedAlgorithmicMedia", "XMP: composite with algorithmic media"),
]

_PNG_AI_TEXT_KEYS = {
    "parameters": "AUTOMATIC1111 / Stable Diffusion parameters block",
    "prompt": "ComfyUI prompt graph",
    "workflow": "ComfyUI workflow graph",
    "sd-metadata": "InvokeAI generation metadata",
    "dream": "InvokeAI dream line",
    "generation_data": "Generator metadata block",
}


def sha256_hex(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------

def inspect_metadata(image: Image.Image, raw_bytes: bytes) -> list[Finding]:
    findings: list[Finding] = []

    # --- PNG text chunks written by generator UIs -------------------------
    info = getattr(image, "text", None) or image.info or {}
    for key, meaning in _PNG_AI_TEXT_KEYS.items():
        if key in info:
            snippet = str(info[key])[:400]
            findings.append(Finding(
                label=f"Embedded {meaning}",
                detail=f"Chunk `{key}` present. Excerpt: {snippet}",
                direction="ai", strength="definitive",
            ))

    # --- Raw byte scan for generator names / provenance labels ------------
    seen = set()
    for marker, name in _GENERATOR_BYTE_MARKERS:
        if name not in seen and marker in raw_bytes:
            seen.add(name)
            findings.append(Finding(
                label=f"Generator signature: {name}",
                detail=f"The byte sequence `{marker.decode(errors='replace')}` "
                       f"appears inside the file's metadata.",
                direction="ai", strength="definitive",
            ))

    # C2PA / Content Credentials container (provenance manifest present).
    if b"c2pa" in raw_bytes or b"jumb" in raw_bytes[:200000]:
        findings.append(Finding(
            label="C2PA / Content Credentials manifest detected",
            detail="The file carries a provenance manifest. Many AI tools "
                   "(DALL-E, Firefly) attach one that names the generator; "
                   "cameras and editors can attach one too. Inspect at "
                   "contentcredentials.org/verify for the signed details.",
            direction="neutral", strength="moderate",
        ))

    # --- EXIF ---------------------------------------------------------------
    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if exif and len(exif):
        tag_names = {ExifTags.TAGS.get(t, str(t)): v for t, v in exif.items()}
        make = str(tag_names.get("Make", "")).strip()
        model = str(tag_names.get("Model", "")).strip()
        software = str(tag_names.get("Software", "")).strip()

        if software:
            low = software.lower()
            gen_words = ("midjourney", "stable diffusion", "dall", "firefly",
                         "imagen", "grok", "flux")
            if any(w in low for w in gen_words):
                findings.append(Finding(
                    label=f"EXIF Software tag names a generator: {software}",
                    detail="The Software field explicitly credits an AI image "
                           "generator.",
                    direction="ai", strength="definitive",
                ))
            else:
                findings.append(Finding(
                    label=f"EXIF Software: {software}",
                    detail="Editing/processing software recorded. Not evidence "
                           "of generation by itself.",
                    direction="neutral", strength="weak",
                ))

        if make or model:
            # Detailed capture data (exposure etc.) lives in the Exif IFD.
            capture_tags = 0
            try:
                ifd = exif.get_ifd(ExifTags.IFD.Exif)
                interesting = {"ExposureTime", "FNumber", "ISOSpeedRatings",
                               "FocalLength", "LensModel", "DateTimeOriginal"}
                capture_tags = sum(
                    1 for t in ifd
                    if ExifTags.TAGS.get(t, "") in interesting
                )
            except Exception:
                pass

            if capture_tags >= 3:
                findings.append(Finding(
                    label=f"Camera EXIF present: {make} {model}".strip(),
                    detail=f"{capture_tags} capture parameters recorded "
                           "(exposure, aperture, lens...). Consistent with a "
                           "real camera file — though EXIF can be forged or "
                           "transplanted.",
                    direction="real", strength="moderate",
                ))
            else:
                findings.append(Finding(
                    label=f"Camera make/model tag: {make} {model}".strip(),
                    detail="Camera named but few capture parameters — weak "
                           "authenticity signal (tags are trivially editable).",
                    direction="real", strength="weak",
                ))

        # GPS block is another mild authenticity hint.
        try:
            gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
            if gps and len(gps):
                findings.append(Finding(
                    label="GPS coordinates embedded",
                    detail="Geotag present — typical of phone photos, rarely "
                           "present in generated images.",
                    direction="real", strength="weak",
                ))
        except Exception:
            pass
    else:
        findings.append(Finding(
            label="No EXIF metadata",
            detail="File carries no camera metadata. Screenshots, web "
                   "re-encodes AND most AI generators all strip or never "
                   "write EXIF — suspicious but far from conclusive.",
            direction="neutral", strength="weak",
        ))

    return findings


# --------------------------------------------------------------------------
# Error Level Analysis
# --------------------------------------------------------------------------

def error_level_analysis(image: Image.Image, quality: int = 90,
                         scale: float = 18.0) -> tuple[Image.Image, float]:
    """Re-save as JPEG and amplify the difference.

    Uniform, low error levels are typical of fully synthetic images (every
    pixel rendered in one pass); patchy levels can betray splices/edits.
    Returns (ela_image, mean_error 0..255).
    """
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)
    diff = ImageChops.difference(rgb, resaved)
    mean_err = float(np.asarray(diff, dtype=np.float32).mean())
    ela = ImageEnhance.Brightness(diff).enhance(scale)
    return ela, mean_err


# --------------------------------------------------------------------------
# FFT spectrum
# --------------------------------------------------------------------------

def fft_spectrum(image: Image.Image, max_side: int = 1024) -> Image.Image:
    """Log-magnitude 2D FFT of the luminance channel.

    Diffusion/GAN images often show star-like spokes, grid dots or
    unusually clean high-frequency falloff; camera sensor noise fills the
    spectrum more evenly.
    """
    gray = image.convert("L")
    if max(gray.size) > max_side:
        gray.thumbnail((max_side, max_side))
    arr = np.asarray(gray, dtype=np.float32)
    # Window to suppress edge artifacts that would draw a fake cross.
    wy = np.hanning(arr.shape[0])[:, None]
    wx = np.hanning(arr.shape[1])[None, :]
    spec = np.fft.fftshift(np.fft.fft2(arr * wy * wx))
    mag = np.log1p(np.abs(spec))
    mag = (mag - mag.min()) / max(mag.max() - mag.min(), 1e-9)
    return Image.fromarray((mag * 255).astype(np.uint8))
