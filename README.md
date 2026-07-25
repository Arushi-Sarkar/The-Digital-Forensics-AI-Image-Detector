# AI Image Detector — Digital Forensics Lab

A Streamlit app that inspects an uploaded (or URL-fetched) image and reports
whether it looks like real photography or AI-generated content — with a
**Fake Probability Score** and a forensic breakdown of *why*.

## How it works

Four independent signals are gathered and fused into one score:

1. **ML Model 1 — Deepfake classifiers.** Pre-trained Hugging Face
   image-classification models fine-tuned to separate diffusion-model output
   (Stable Diffusion / SDXL / Midjourney-style artifacts) from real photos.
   Runs locally on CPU; models are selectable in the sidebar and cached after
   first download.
2. **ML Model 2 — Vision-language analysis.** The image is sent to Claude
   (`claude-opus-4-8`) with a digital-forensics system prompt and a strict
   JSON schema. It returns specific, located findings — garbled sign text,
   shadows that contradict the light source, warped hands, "dream blur"
   textures — not generic prose. Requires an Anthropic API key.
3. **Classical forensics.** Metadata/EXIF inspection (a Stable Diffusion
   `parameters` chunk or a Midjourney/DALL·E signature is treated as
   decisive), Error Level Analysis, and an FFT frequency-spectrum view.
4. **Evidence fusion.** The classifier ensemble, the VLM score, and metadata
   nudges are combined into a single 0–100% Fake Probability, banded into
   Likely Authentic → Probably Authentic → Suspicious → Likely AI-Generated.
   A confirmed generator signature in the file's own metadata floors the
   score near 100% regardless of the other signals.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The classifiers run fully offline after their first download (~350 MB each).
To enable the Claude vision pass, either export `ANTHROPIC_API_KEY` before
launching, or paste a key into the sidebar at runtime (kept in memory only,
never written to disk).

## Project layout

```
app.py                   Streamlit UI — intake, verdict banner, charts, tabs
detector/
  classifier.py           HF image-classification ensemble (ML Model 1)
  vlm.py                  Claude vision-language forensic pass (ML Model 2)
  forensics.py            Metadata/EXIF, Error Level Analysis, FFT spectrum
  scoring.py               Evidence fusion → Fake Probability Score
  report.py               Markdown case-report builder (downloadable)
```

## Notes

- Nothing is persisted server-side; each case exists only for the session.
- Detection is probabilistic evidence, not proof — novel generators can slip
  past classifiers, and heavily edited real photos can trip forensic checks.
