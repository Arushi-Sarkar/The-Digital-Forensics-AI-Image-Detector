"""AI Image Detector — a digital-forensics lab for spotting AI-generated images.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
import os
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from detector import forensics, scoring, vlm as vlm_mod
from detector.classifier import AVAILABLE_MODELS, DEFAULT_MODELS, run_detector
from detector.report import build_report

# ---------------------------------------------------------------------------
# Palette (dark mode — validated forensic dashboard palette)
# ---------------------------------------------------------------------------
C = {
    "page": "#0d0d0d", "surface": "#1a1a19", "ink": "#ffffff",
    "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
    "baseline": "#383835", "border": "rgba(255,255,255,0.10)",
    "blue": "#3987e5",
    "good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a",
    "critical": "#d03b3b",
}
BAND_ICON = {"good": "✅", "warning": "🟡", "serious": "🟠", "critical": "🚨"}

st.set_page_config(
    page_title="AI Image Detector — Forensics Lab",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
  .stApp {{ background: {C['page']}; }}
  .block-container {{ padding-top: 2.2rem; max-width: 1200px; }}

  .case-chip {{
    display:inline-block; font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
    font-size: 0.72rem; letter-spacing: .12em; color: {C['muted']};
    border: 1px solid {C['border']}; border-radius: 4px;
    padding: 2px 10px; margin-right: 8px; text-transform: uppercase;
  }}
  .lab-title {{
    font-size: 2.1rem; font-weight: 750; color: {C['ink']};
    letter-spacing: -0.02em; margin: 0.35rem 0 0 0;
  }}
  .lab-sub {{ color: {C['ink2']}; margin-top: .2rem; font-size: 1.0rem; }}

  .verdict-banner {{
    border-radius: 12px; padding: 22px 26px; margin: 6px 0 14px 0;
    background: {C['surface']}; border: 1px solid {C['border']};
    border-left: 6px solid var(--band);
  }}
  .verdict-label {{
    font-family: ui-monospace, Consolas, monospace; font-size: .78rem;
    letter-spacing: .18em; color: {C['muted']}; text-transform: uppercase;
  }}
  .verdict-band {{ font-size: 1.7rem; font-weight: 800; color: var(--band); margin: 2px 0; }}
  .verdict-head {{ color: {C['ink2']}; font-size: .98rem; }}
  .hero-score {{
    font-size: 3.4rem; font-weight: 800; color: {C['ink']};
    line-height: 1; text-align: right;
  }}
  .hero-caption {{ color: {C['muted']}; font-size: .8rem; text-align: right;
    text-transform: uppercase; letter-spacing: .12em; }}

  .meter-track {{
    position: relative; height: 14px; border-radius: 7px;
    background: {C['grid']}; margin: 14px 0 4px 0; overflow: hidden;
  }}
  .meter-fill {{ position:absolute; left:0; top:0; bottom:0;
    border-radius: 7px; background: var(--band); }}
  .meter-ticks {{ display:flex; justify-content:space-between;
    color:{C['muted']}; font-size:.7rem;
    font-family: ui-monospace, Consolas, monospace; }}

  .sig-card {{
    background: {C['surface']}; border: 1px solid {C['border']};
    border-radius: 10px; padding: 14px 18px; height: 100%;
  }}
  .sig-title {{ color: {C['muted']}; font-size: .72rem; text-transform: uppercase;
    letter-spacing: .12em; font-family: ui-monospace, Consolas, monospace; }}
  .sig-value {{ font-size: 1.65rem; font-weight: 750; margin-top: 2px; }}
  .sig-note {{ color: {C['ink2']}; font-size: .8rem; margin-top: 2px; }}

  .finding {{
    background: {C['surface']}; border: 1px solid {C['border']};
    border-left: 4px solid var(--edge); border-radius: 8px;
    padding: 10px 14px; margin-bottom: 8px;
  }}
  .finding b {{ color: {C['ink']}; }}
  .finding .detail {{ color: {C['ink2']}; font-size: .88rem; margin-top: 2px; }}
  .finding .tag {{
    font-family: ui-monospace, Consolas, monospace; font-size: .68rem;
    color: {C['muted']}; text-transform: uppercase; letter-spacing: .1em;
  }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached model loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _cached_pipeline(model_id: str):
    from detector.classifier import load_detector
    return load_detector(model_id)


# ---------------------------------------------------------------------------
# Sidebar — case settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🕵️ Forensics Lab")
    st.caption("Configure the examination pipeline.")

    model_ids = st.multiselect(
        "Deepfake classifiers (ML Model 1)",
        options=list(AVAILABLE_MODELS),
        default=DEFAULT_MODELS,
        format_func=lambda m: AVAILABLE_MODELS[m]["short"],
        help="Each model downloads once (~350 MB) then runs locally on CPU. "
             "Select several for an ensemble second opinion.",
    )
    for m in model_ids:
        st.caption(f"**{AVAILABLE_MODELS[m]['short']}** — {AVAILABLE_MODELS[m]['blurb']}")

    st.divider()
    st.markdown("**Vision-language analysis (ML Model 2)**")
    env_key = os.environ.get("ANTHROPIC_API_KEY", "")
    api_key = st.text_input(
        "Anthropic API key",
        value="", type="password",
        placeholder="sk-ant-..." if not env_key else "Using ANTHROPIC_API_KEY from env",
        help="Claude examines the image like a human expert — reading signs, "
             "checking shadows and anatomy. Get a key at console.anthropic.com.",
    ) or env_key
    vlm_enabled = st.toggle("Enable Claude vision analysis", value=bool(api_key),
                            disabled=not api_key)
    if not api_key:
        st.caption("🔒 Add a key to unlock the expert visual report.")

    st.divider()
    with st.expander("ℹ️ How the verdict is computed"):
        st.markdown(
            "- **Classifiers** give a baseline AI-probability.\n"
            "- **Claude** hunts for visual anomalies (gibberish text, "
            "impossible shadows, warped hands...).\n"
            "- **Metadata** can be decisive: a Stable Diffusion parameters "
            "block is a confession; rich camera EXIF leans authentic.\n"
            "- Scores fuse into one **Fake Probability** — evidence, not proof."
        )

    if st.session_state.get("history"):
        st.divider()
        st.markdown("**🗂️ Case history**")
        for h in reversed(st.session_state["history"][-6:]):
            st.caption(f"{BAND_ICON[h['band_key']]} `{h['sha'][:10]}` "
                       f"{h['name'][:22]} — **{h['score']:.0%}**")


# ---------------------------------------------------------------------------
# Header + intake
# ---------------------------------------------------------------------------
st.markdown(
    '<span class="case-chip">Digital Forensics Unit</span>'
    '<span class="case-chip">Media Authenticity Lab</span>',
    unsafe_allow_html=True,
)
st.markdown('<div class="lab-title">🕵️ AI Image Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="lab-sub">Upload a questionable image. Two ML systems and '
    'classical forensics will estimate whether it is real photography or '
    'AI-generated — and point out the exact flaws.</div>',
    unsafe_allow_html=True,
)
st.write("")

up_col, url_col = st.columns([3, 2])
with up_col:
    uploaded = st.file_uploader(
        "Evidence intake — drop an image",
        type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"],
        help="JPEG keeps the most metadata; PNGs from generator UIs often "
             "carry the whole prompt.",
    )
with url_col:
    url = st.text_input("...or paste an image URL", placeholder="https://...")
    fetch = st.button("Fetch from URL", width="stretch",
                      disabled=not url.strip())

if fetch and url.strip():
    try:
        import requests
        r = requests.get(url.strip(), timeout=15,
                         headers={"User-Agent": "Mozilla/5.0 (forensics-lab)"})
        r.raise_for_status()
        st.session_state["url_bytes"] = r.content
        st.session_state["url_name"] = url.strip().split("/")[-1][:60] or "url-image"
    except Exception as exc:
        st.error(f"Could not fetch that URL: {exc}")

raw: bytes | None = None
filename = ""
if uploaded is not None:
    raw, filename = uploaded.getvalue(), uploaded.name
elif "url_bytes" in st.session_state:
    raw, filename = st.session_state["url_bytes"], st.session_state["url_name"]

if raw is None:
    st.info("📥 Drop an image above (or fetch one by URL) to open a case file.")
    st.stop()

try:
    image = Image.open(io.BytesIO(raw))
    image.load()
except Exception:
    st.error("That file could not be decoded as an image.")
    st.stop()

sha = forensics.sha256_hex(raw)

prev_col, act_col = st.columns([2, 3])
with prev_col:
    st.image(image, caption=f"{filename} — {image.width}x{image.height}px",
             width="stretch")
with act_col:
    st.markdown(
        f'<span class="case-chip">Case {sha[:12]}</span>'
        f'<span class="case-chip">{len(raw)/1024:.0f} KB</span>'
        f'<span class="case-chip">{(image.format or "?")}</span>',
        unsafe_allow_html=True,
    )
    st.write("")
    run = st.button("🔬 Run forensic analysis", type="primary",
                    width="stretch",
                    disabled=not (model_ids or (vlm_enabled and api_key)))
    if not model_ids and not (vlm_enabled and api_key):
        st.warning("Select at least one classifier or enable Claude analysis.")
    st.caption("Runs locally except the optional Claude pass. "
               "Nothing is stored server-side.")

# ---------------------------------------------------------------------------
# Analysis (results cached in session_state, keyed by evidence + settings)
# ---------------------------------------------------------------------------
run_key = f"{sha}|{','.join(sorted(model_ids))}|vlm={vlm_enabled and bool(api_key)}"

if run:
    result: dict = {"key": run_key}
    with st.status("Opening case file...", expanded=True) as status:
        st.write("🧾 Inspecting metadata & embedded chunks...")
        result["findings"] = forensics.inspect_metadata(image, raw)

        st.write("🧪 Running Error Level Analysis + FFT spectrum...")
        ela_img, ela_mean = forensics.error_level_analysis(image)
        result["ela_img"], result["ela_mean"] = ela_img, ela_mean
        result["fft_img"] = forensics.fft_spectrum(image)

        result["detectors"] = []
        for m in model_ids:
            st.write(f"🤖 Classifier: `{m}` (first run downloads the model)...")
            _cached_pipeline(m)  # warm the cache with a spinner-friendly step
            result["detectors"].append(run_detector(m, image))

        if vlm_enabled and api_key:
            st.write("🧠 Claude is examining the image like a human expert...")
            result["vlm"] = vlm_mod.analyze_image(image, api_key=api_key)
            if not result["vlm"].ok:
                st.write(f"⚠️ VLM pass failed: {result['vlm'].error}")
        else:
            result["vlm"] = None

        st.write("⚖️ Fusing evidence...")
        result["verdict"] = scoring.fuse(result["detectors"], result["findings"],
                                         result["vlm"])
        status.update(label="Examination complete", state="complete",
                      expanded=False)

    st.session_state["result"] = result
    st.session_state.setdefault("history", []).append({
        "sha": sha, "name": filename,
        "score": result["verdict"].fake_probability,
        "band_key": result["verdict"].band_key,
        "time": datetime.now().strftime("%H:%M"),
    })

result = st.session_state.get("result")
if not result or result.get("key") != run_key:
    if result:
        st.info("Evidence or settings changed — run the analysis again for "
                "an up-to-date verdict.")
    st.stop()

verdict: scoring.Verdict = result["verdict"]
band_color = C[verdict.band_key]
pct = verdict.fake_probability * 100

# ---------------------------------------------------------------------------
# Verdict banner + meter
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="verdict-banner" style="--band:{band_color}">
  <div style="display:flex; justify-content:space-between; align-items:center; gap:24px;">
    <div style="flex:1;">
      <div class="verdict-label">Examiner verdict</div>
      <div class="verdict-band">{BAND_ICON[verdict.band_key]} {verdict.band}</div>
      <div class="verdict-head">{verdict.headline}</div>
    </div>
    <div>
      <div class="hero-score">{pct:.1f}%</div>
      <div class="hero-caption">Fake probability</div>
    </div>
  </div>
  <div class="meter-track"><div class="meter-fill" style="--band:{band_color}; width:{pct:.1f}%"></div></div>
  <div class="meter-ticks"><span>0 — authentic</span><span>25</span><span>50</span><span>75</span><span>100 — AI</span></div>
</div>
""", unsafe_allow_html=True)

if verdict.hard_evidence:
    st.error(f"🚨 **Decisive evidence found:** {verdict.hard_evidence} — the file "
             "itself records that it was AI-generated.", icon="🧾")

# --- signal cards -----------------------------------------------------------
cards = []
for d in result["detectors"]:
    name = AVAILABLE_MODELS.get(d.model_id, {}).get("short", d.model_id)
    if d.error:
        cards.append((name, "—", f"error: {d.error[:60]}", C["muted"]))
    else:
        v = d.ai_probability
        col = C["critical"] if v >= 0.75 else C["serious"] if v >= 0.5 \
            else C["warning"] if v >= 0.25 else C["good"]
        cards.append((name, f"{v:.0%}", "AI probability", col))
vlm_res = result["vlm"]
if vlm_res is not None:
    if vlm_res.ok:
        v = vlm_res.ai_probability
        col = C["critical"] if v >= 0.75 else C["serious"] if v >= 0.5 \
            else C["warning"] if v >= 0.25 else C["good"]
        cards.append(("Claude vision analysis", f"{v:.0%}",
                      vlm_res.assessment.replace("_", " "), col))
    else:
        cards.append(("Claude vision analysis", "—", vlm_res.error or "failed",
                      C["muted"]))
n_ai = sum(1 for f in result["findings"] if f.direction == "ai")
n_real = sum(1 for f in result["findings"] if f.direction == "real")
meta_col = C["critical"] if n_ai else C["good"] if n_real else C["muted"]
cards.append(("Metadata signals", f"{n_ai} AI / {n_real} authentic",
              "embedded evidence markers", meta_col))

cols = st.columns(len(cards))
for col, (title, value, note, color) in zip(cols, cards):
    with col:
        st.markdown(
            f'<div class="sig-card"><div class="sig-title">{title}</div>'
            f'<div class="sig-value" style="color:{color}">{value}</div>'
            f'<div class="sig-note">{note}</div></div>',
            unsafe_allow_html=True,
        )
st.write("")

# --- evidence contribution chart ---------------------------------------------
if verdict.components:
    comps = verdict.components
    fig = go.Figure()
    fig.add_shape(type="line", x0=50, x1=50, y0=-0.5, y1=len(comps) - 0.5,
                  line=dict(color=C["baseline"], width=1, dash="dot"))
    fig.add_trace(go.Bar(
        x=[c["score"] * 100 for c in comps],
        y=[c["source"] for c in comps],
        orientation="h",
        marker=dict(color=C["blue"], cornerradius=4),
        width=0.45,
        text=[f'{c["score"] * 100:.0f}%' for c in comps],
        textposition="outside",
        textfont=dict(color=C["ink"]),
        hovertemplate="<b>%{y}</b><br>AI probability: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Evidence sources — AI probability by signal",
                   font=dict(size=14, color=C["ink2"])),
        height=90 + 52 * len(comps),
        margin=dict(l=10, r=30, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 108], showgrid=True, gridcolor=C["grid"],
                   zeroline=False, ticksuffix="%",
                   tickfont=dict(color=C["muted"], size=11)),
        yaxis=dict(showgrid=False, tickfont=dict(color=C["ink2"], size=12),
                   autorange="reversed"),
        font=dict(family='system-ui, "Segoe UI", sans-serif'),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch",
                    config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Detail tabs
# ---------------------------------------------------------------------------
tab_vis, tab_meta, tab_vlm, tab_report = st.tabs(
    ["🔍 Visual forensics", "🧾 Metadata evidence", "🧠 Claude's expert report",
     "📄 Full case report"]
)

with tab_vis:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Error Level Analysis (ELA)**")
        st.image(result["ela_img"], width="stretch")
        st.caption(
            f"Mean re-compression error: **{result['ela_mean']:.2f}**. "
            "ELA re-saves the image and amplifies what changed. Real photos "
            "show varied error tracking detail and edges; fully synthetic "
            "images are often eerily uniform, and a pasted/edited region "
            "glows differently from its surroundings."
        )
    with c2:
        st.markdown("**FFT frequency spectrum**")
        st.image(result["fft_img"], width="stretch")
        st.caption(
            "The 2-D Fourier transform of luminance. Camera sensor noise "
            "fills the spectrum evenly; generators often leave star-like "
            "spokes, grid dots, or an unnaturally clean high-frequency "
            "falloff — fingerprints of the upsampling process."
        )

with tab_meta:
    if not result["findings"]:
        st.info("No notable metadata found.")
    edge = {"ai": C["critical"], "real": C["good"], "neutral": C["muted"]}
    for f in result["findings"]:
        st.markdown(
            f'<div class="finding" style="--edge:{edge[f.direction]}">'
            f'<span class="tag">{f.direction} · {f.strength}</span><br>'
            f'<b>{f.label}</b><div class="detail">{f.detail}</div></div>',
            unsafe_allow_html=True,
        )

with tab_vlm:
    if vlm_res is None:
        st.info("🔒 Claude vision analysis was not run. Add an Anthropic API "
                "key in the sidebar to get an expert visual report that "
                "pinpoints anomalies — garbled text, impossible lighting, "
                "warped anatomy — with locations.")
    elif not vlm_res.ok:
        st.error(f"VLM analysis failed: {vlm_res.error}")
    else:
        st.markdown(f"**Assessment:** `{vlm_res.assessment}` — "
                    f"{vlm_res.ai_probability:.0%} AI probability")
        st.markdown(f"> {vlm_res.summary}")
        sev_edge = {"smoking_gun": C["critical"], "strong": C["serious"],
                    "moderate": C["warning"], "minor": C["muted"]}
        sev_icon = {"smoking_gun": "🚨", "strong": "🔴", "moderate": "🟠",
                    "minor": "🟡"}
        for f in vlm_res.findings:
            sev = f.get("severity", "minor")
            st.markdown(
                f'<div class="finding" style="--edge:{sev_edge.get(sev, C["muted"])}">'
                f'<span class="tag">{f.get("category", "other").replace("_", " ")}'
                f' · {sev.replace("_", " ")}</span><br>'
                f'<b>{sev_icon.get(sev, "•")} {f.get("location", "")}</b>'
                f'<div class="detail">{f.get("observation", "")}</div></div>',
                unsafe_allow_html=True,
            )

with tab_report:
    md = build_report(
        filename=filename, sha256=sha, dimensions=(image.width, image.height),
        file_size=len(raw), verdict=verdict, detectors=result["detectors"],
        findings=result["findings"], vlm=vlm_res, ela_mean=result["ela_mean"],
    )
    st.download_button("⬇️ Download report (Markdown)", md,
                       file_name=f"forensic-report-{sha[:12]}.md",
                       mime="text/markdown", type="primary")
    st.markdown(md)

st.divider()
st.caption("⚖️ Automated detection is probabilistic. Detectors can be fooled "
           "by novel generators and can flag heavily edited real photos. "
           "Use this as evidence to inform judgment — not as proof.")
