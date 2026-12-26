"""TruthGuard AI — Bright Editorial Multi-Color Forensic Studio.

Self-contained PyTorch web server (`http://127.0.0.1:8000`) automatically loading:
  - FaceForensics++ Pretrained EfficientNet-B0 (224x224 RGB) from `artifacts/image_cnn.pt`
  - Text Misinformation Residual MLP from `artifacts/text_mlp.pt` + `text_pipeline.joblib`
  - Fallback compatibility with legacy 64x64 grayscale Compact CNN checkpoints

Design & UX:
  - Bright warm-porcelain white canvas (#F7F6F3) with crisp pure-white cards (#FFFFFF)
    and zero dark blue/navy anywhere
  - Rich jewel-tone multi-color identity for each of the 4 modalities:
      01. Vision & Video  -> Emerald & Deep Teal (#059669 / #0F766E)
      02. Speech & Audio  -> Royal Plum & Berry Pink (#9333EA / #DB2777)
      03. Language & Text -> Saffron Amber & Tangerine (#D97706 / #EA580C)
      04. Final Score     -> Charcoal + Dynamic Emerald -> Amber -> Crimson Rose (#E11D48)
  - Plain-English labels, inline hints, and a 1-click "Plain-English Guide" drawer
  - Complete "Clear All" reset clearing every input, canvas, audio plot, badge,
    metric, slider, bar, gauge, formula, error, and cached result state
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from PIL import Image
import torch

from src.config import DEFAULT_CONFIG, FusionConfig
from src.data.image_dataset import preprocess_pil_image
from src.data.text_dataset import TextPipeline
from src.models.fusion_scorer import calculate_final_risk
from src.models.image_model import load_visual_model
from src.models.text_model import TextMisinformationMLP


def _configure_safe_cpu() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    return torch.device("cpu")


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TruthGuard AI — Multimodal Deepfake Review Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <style>
    :root {
      /* Bright Warm Porcelain Canvas — Zero Dark Blue! */
      --bg: #f7f6f3;
      --surface: #ffffff;
      --surface-soft: #faf9f6;
      --mat: #f1f0ec;
      --line: #e4e2dc;
      --line-strong: #d4d1c9;
      --ink: #18181b;
      --muted: #52525b;
      --dim: #71717a;

      /* Distinct Jewel-Tone Modality Palette */
      --cv: #059669;
      --cv-deep: #047857;
      --cv-soft: #ecfdf5;
      --cv-line: #a7f3d0;

      --aud: #9333ea;
      --aud2: #db2777;
      --aud-soft: #fdf2f8;
      --aud-line: #f5d0fe;

      --nlp: #d97706;
      --nlp2: #ea580c;
      --nlp-soft: #fffbeb;
      --nlp-line: #fde68a;

      --danger: #e11d48;
      --danger-soft: #fff1f2;
      --danger-line: #fecdd3;
      --shadow: 0 10px 28px rgba(24, 24, 27, 0.055), 0 1px 2px rgba(24, 24, 27, 0.04);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      font-family: "Plus Jakarta Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
      line-height: 1.5;
      background:
        radial-gradient(900px 440px at 0% 0%, rgba(16, 185, 129, 0.09), transparent 58%),
        radial-gradient(820px 420px at 52% -6%, rgba(219, 39, 119, 0.075), transparent 56%),
        radial-gradient(900px 460px at 100% 0%, rgba(245, 158, 11, 0.09), transparent 58%),
        var(--bg);
      min-height: 100vh;
    }
    .mono {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
      font-variant-numeric: tabular-nums;
    }

    /* Crisp White Sticky Top Bar */
    header {
      position: sticky;
      top: 0;
      z-index: 30;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--line);
    }
    .hdr-stripe {
      height: 4px;
      background: linear-gradient(90deg, #059669 0%, #10b981 26%, #9333ea 50%, #db2777 68%, #ea580c 84%, #f59e0b 100%);
    }
    .hdr-inner {
      max-width: 1380px;
      margin: 0 auto;
      padding: 13px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 24px;
    }
    .brand {
      font-size: 20px;
      font-weight: 800;
      letter-spacing: -0.025em;
      color: var(--ink);
      white-space: nowrap;
      flex-shrink: 0;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-mark {
      width: 32px;
      height: 32px;
      border-radius: 9px;
      background: linear-gradient(135deg, #059669, #9333ea 55%, #db2777);
      display: grid;
      place-items: center;
      color: #fff;
      font-size: 13px;
      font-weight: 800;
      letter-spacing: -0.02em;
      box-shadow: 0 4px 12px rgba(147, 51, 234, 0.24);
    }
    .hdr-meta {
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .hdr-meta strong { color: var(--cv-deep); font-weight: 700; }
    .guide-btn {
      background: var(--ink);
      color: #fff;
      border: 0;
      border-radius: 9px;
      padding: 9px 16px;
      font-family: inherit;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      flex-shrink: 0;
      transition: transform 0.14s ease, opacity 0.14s ease;
    }
    .guide-btn:hover { opacity: 0.9; transform: translateY(-1px); }

    /* Plain-English Guide Drawer */
    .guide-drawer {
      max-width: 1380px;
      margin: 18px auto 0;
      padding: 0 24px;
      display: none;
    }
    .guide-drawer.open { display: block; }
    .guide-grid {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 20px;
      box-shadow: var(--shadow);
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
    }
    @media (max-width: 980px) { .guide-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 600px) { .guide-grid { grid-template-columns: 1fr; } }
    .g-item {
      border-radius: 12px;
      padding: 14px;
      font-size: 12.5px;
      color: #3f3f46;
      line-height: 1.5;
    }
    .g-item h3 { margin: 0 0 6px; font-size: 13.5px; font-weight: 800; color: var(--ink); }
    .g-item.cv { background: var(--cv-soft); }
    .g-item.aud { background: var(--aud-soft); }
    .g-item.nlp { background: var(--nlp-soft); }
    .g-item.fus { background: #f4f4f2; }

    /* Hero Intro Strip */
    .intro {
      max-width: 1380px;
      margin: 0 auto;
      padding: 20px 24px 0;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
      flex-wrap: wrap;
    }
    .intro h1 {
      margin: 0;
      font-size: 24px;
      font-weight: 800;
      letter-spacing: -0.03em;
      color: var(--ink);
      text-wrap: balance;
    }
    .intro p {
      margin: 0;
      font-size: 13px;
      color: var(--muted);
    }

    /* Main Workspace Layout */
    main {
      max-width: 1380px;
      margin: 0 auto;
      padding: 18px 24px 56px;
      display: grid;
      grid-template-columns: 1.62fr 1fr;
      gap: 22px;
      align-items: start;
    }
    @media (max-width: 1024px) { main { grid-template-columns: 1fr; } }

    /* Pure White Single-Elevation Cards with Colored Top Bands */
    .panel {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 18px;
      overflow: hidden;
      box-shadow: var(--shadow);
    }
    .panel + .panel { margin-top: 20px; }

    .panel-top {
      padding: 18px 22px 15px;
      border-bottom: 1px solid var(--line);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      flex-wrap: nowrap;
    }
    @media (max-width: 780px) { .panel-top { flex-wrap: wrap; align-items: flex-start; } }
    .cv-panel .panel-top { background: linear-gradient(135deg, #ecfdf5 0%, #f0fdfa 100%); }
    .aud-panel .panel-top { background: linear-gradient(135deg, #faf5ff 0%, #fdf2f8 100%); }
    .nlp-panel .panel-top { background: linear-gradient(135deg, #fffbeb 0%, #fff7ed 100%); }
    .fus-panel .panel-top { background: linear-gradient(135deg, #fafafa 0%, #f4f4f1 100%); }

    .panel-body { padding: 20px 22px 22px; }

    .kicker {
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.01em;
      margin-bottom: 3px;
    }
    .kicker.cv { color: var(--cv-deep); }
    .kicker.aud { color: var(--aud); }
    .kicker.nlp { color: #b45309; }
    .kicker.fus { color: #3f3f46; }

    h2 { margin: 0; font-size: 17px; font-weight: 800; letter-spacing: -0.015em; color: var(--ink); }
    .sub { margin: 3px 0 0; font-size: 12.5px; color: var(--muted); }

    /* Interactive Segmented Tabs */
    .tabs {
      display: inline-flex;
      background: rgba(255, 255, 255, 0.88);
      border: 1px solid var(--cv-line);
      border-radius: 10px;
      padding: 3px;
      gap: 2px;
      flex-shrink: 0;
    }
    .tab {
      background: transparent;
      border: 0;
      color: var(--cv-deep);
      font-family: inherit;
      font-size: 11px;
      font-weight: 700;
      padding: 6px 9px;
      border-radius: 7px;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.14s ease;
    }
    .tab:hover { background: rgba(5, 150, 105, 0.08); }
    .tab.active {
      background: var(--cv);
      color: #ffffff;
      box-shadow: 0 2px 8px rgba(5, 150, 105, 0.25);
    }

    .mode-explainer {
      font-size: 12.5px;
      color: #065f46;
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 14px;
    }

    /* Light-Mode Studio Media Stage */
    .stage {
      background-color: var(--mat);
      background-image: radial-gradient(#d6d3cd 1px, transparent 1px);
      background-size: 16px 16px;
      border: 1px dashed var(--line-strong);
      border-radius: 12px;
      overflow: hidden;
      min-height: 250px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    canvas.main-canvas { display: block; width: 100%; max-height: 420px; object-fit: contain; height: auto; background: #fff; }
    .drop-hint {
      color: var(--muted);
      font-size: 13px;
      text-align: center;
      padding: 54px 24px;
      max-width: 460px;
    }
    .drop-hint strong {
      color: var(--ink);
      display: block;
      margin-bottom: 6px;
      font-size: 15px;
      font-weight: 700;
    }

    .frame-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 12px; }
    @media (max-width: 680px) { .frame-strip { grid-template-columns: repeat(2, 1fr); } }
    .frame-card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 10px;
      overflow: hidden;
      cursor: pointer;
      transition: border-color 0.14s ease, transform 0.14s ease;
    }
    .frame-card:hover { border-color: var(--cv); transform: translateY(-1px); }
    .frame-card img { width: 100%; height: 76px; object-fit: cover; display: block; }
    .frame-meta {
      padding: 6px 9px;
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--muted);
      background: var(--surface-soft);
    }

    /* Controls & Buttons */
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 16px; }
    button { font-family: inherit; }
    button:focus-visible, textarea:focus-visible, input:focus-visible {
      outline: 2px solid var(--aud);
      outline-offset: 2px;
    }
    button.primary {
      background: linear-gradient(135deg, #9333ea 0%, #db2777 52%, #ea580c 100%);
      color: #ffffff;
      border: 0;
      border-radius: 10px;
      padding: 12px 24px;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      box-shadow: 0 8px 20px rgba(219, 39, 119, 0.25);
      transition: transform 0.14s ease, filter 0.14s ease;
    }
    button.primary:hover { filter: brightness(1.06); transform: translateY(-1px); }
    button.primary:disabled { opacity: 0.65; cursor: wait; transform: none; }

    button.cv-btn {
      background: var(--cv);
      color: #ffffff;
      border: 0;
      border-radius: 10px;
      padding: 10px 18px;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      box-shadow: 0 4px 12px rgba(5, 150, 105, 0.22);
    }
    button.cv-btn:hover { background: var(--cv-deep); }

    button.aud-btn {
      background: linear-gradient(135deg, #9333ea, #db2777);
      color: #ffffff;
      border: 0;
      border-radius: 10px;
      padding: 10px 18px;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      box-shadow: 0 4px 12px rgba(147, 51, 234, 0.22);
    }
    button.aud-btn:hover { filter: brightness(1.06); }

    button.ghost {
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--line-strong);
      border-radius: 10px;
      padding: 11px 16px;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
    }
    button.ghost:hover { background: var(--surface-soft); border-color: var(--ink); }

    button.danger-btn {
      background: var(--danger-soft);
      color: #be123c;
      border: 1px solid var(--danger-line);
      border-radius: 10px;
      padding: 11px 16px;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
    }
    button.danger-btn:hover { background: #ffe4e6; border-color: #fda4af; }

    input[type="range"] { width: 100%; accent-color: var(--cv); cursor: pointer; }
    #wText { accent-color: var(--nlp); }
    #gamma { accent-color: var(--aud2); }

    /* Clean Unboxed Metric Strip (Hairline Dividers, Zero Box Soup!) */
    .metrics4 {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin-top: 18px;
      padding-top: 16px;
      border-top: 1px solid var(--line);
    }
    @media (max-width: 680px) { .metrics4 { grid-template-columns: repeat(2, 1fr); } }
    .metric-cell {
      padding: 10px 12px;
      border-radius: 10px;
      background: var(--surface-soft);
    }
    .metric-cell.t-cv { background: var(--cv-soft); }
    .metric-cell.t-aud { background: #faf5ff; }
    .metric-cell.t-nlp { background: var(--nlp-soft); }
    .metric-cell.t-rose { background: var(--danger-soft); }
    .metric-cell.t-teal { background: #f0fdfa; }

    .m-label { font-size: 11px; color: var(--muted); font-weight: 600; }
    .m-val { font-size: 22px; font-weight: 700; color: var(--ink); margin-top: 2px; line-height: 1.2; }
    .m-val.c-cv { color: var(--cv-deep); }
    .m-val.c-teal { color: #0f766e; }
    .m-val.c-nlp { color: #b45309; }
    .m-val.c-aud { color: #7e22ce; }
    .m-val.c-rose { color: #be123c; }
    .m-hint { font-size: 11px; color: var(--dim); margin-top: 2px; }

    /* Light-Mode Audio Plots */
    .audio-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    @media (max-width: 680px) { .audio-grid { grid-template-columns: 1fr; } }
    .audio-box {
      background: #faf9f7;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
    }
    .audio-box canvas { width: 100%; height: 104px; display: block; border-radius: 6px; }
    .audio-cap {
      font-size: 11.5px;
      color: #6b21a8;
      font-weight: 700;
      margin-bottom: 6px;
      display: flex;
      justify-content: space-between;
      gap: 8px;
    }

    /* NLP Inputs */
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 680px) { .grid2 { grid-template-columns: 1fr; } }
    label { display: block; font-size: 12.5px; font-weight: 700; color: #92400e; margin-bottom: 6px; }
    textarea {
      width: 100%;
      min-height: 106px;
      background: #fffefb;
      color: var(--ink);
      border: 1px solid #e7d6b3;
      border-radius: 11px;
      padding: 12px 14px;
      font-family: inherit;
      font-size: 13.5px;
      resize: vertical;
      line-height: 1.5;
    }
    textarea::placeholder { color: #a1a1aa; }
    textarea:focus { border-color: var(--nlp); outline: none; box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.14); }

    .align-box {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 10px;
      background: var(--nlp-soft);
      border: 1px solid var(--nlp-line);
      font-size: 12.5px;
      color: #451a03;
    }
    .flag-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
    .flag { font-size: 11.5px; font-weight: 700; padding: 3px 9px; border-radius: 6px; }
    .flag.warn { color: #92400e; background: #fef3c7; }
    .flag.bad { color: #be123c; background: #ffe4e6; }
    .flag.ok { color: #065f46; background: #d1fae5; }

    /* Right Sticky Final Score Console */
    .sticky { position: sticky; top: 82px; }
    .gauge-wrap { display: flex; flex-direction: column; align-items: center; padding: 2px 0 8px; }
    .tier-label {
      font-size: 13px;
      font-weight: 800;
      padding: 6px 14px;
      border-radius: 8px;
      background: #f4f4f1;
      color: var(--muted);
    }

    .bar {
      height: 14px;
      border-radius: 99px;
      background: #ecebe6;
      overflow: hidden;
      display: flex;
      margin: 16px 0 8px;
    }
    .bar div { height: 100%; transition: width 0.30s ease; }
    .legend { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); gap: 8px; flex-wrap: wrap; }
    .leg-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }

    .formula {
      background: #faf9f6;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 11px 13px;
      font-size: 11.5px;
      color: #27272a;
      line-height: 1.55;
      overflow-wrap: anywhere;
      word-break: break-word;
      margin-top: 14px;
    }
    .explain-mini {
      background: #fdf2f8;
      border: 1px solid #fbcfe8;
      border-radius: 10px;
      padding: 11px 13px;
      font-size: 12px;
      color: #500724;
      margin-top: 14px;
      line-height: 1.5;
    }
    .notice {
      background: #f4f4f1;
      border-radius: 10px;
      padding: 11px 13px;
      font-size: 11.5px;
      color: #3f3f46;
      margin-top: 12px;
      line-height: 1.48;
    }
    .err { color: #be123c; font-size: 12.5px; font-weight: 700; margin-top: 10px; min-height: 18px; }
    .slider-label { display: flex; justify-content: space-between; font-size: 12px; color: #27272a; margin-bottom: 4px; font-weight: 600; }
  </style>
</head>
<body>
  <header>
    <div class="hdr-stripe"></div>
    <div class="hdr-inner">
      <div class="brand">
        <div class="brand-mark">TG</div>
        <span>TruthGuard AI</span>
      </div>
      <div class="hdr-meta">
        Multimodal Deepfake Review Studio · NUTECH CS380 · Active model: <strong class="mono" id="activeModelChip">__MODEL_LABEL__</strong>
      </div>
      <button type="button" class="guide-btn" id="guideToggle">Plain-English Guide</button>
    </div>
  </header>

  <!-- 1-Click Plain-English Guide Drawer -->
  <div class="guide-drawer" id="guideDrawer">
    <div class="guide-grid">
      <div class="g-item cv">
        <h3>01. Vision (Emerald)</h3>
        Your trained <strong>EfficientNet-B0</strong> AI checks photos or video frames for fake face patterns trained on FaceForensics++. <strong>Edit Heatmap</strong>, <strong>Outline Map</strong>, and <strong>Sharpness Grid</strong> reveal edited patches.
      </div>
      <div class="g-item aud">
        <h3>02. Audio (Plum &amp; Pink)</h3>
        Draws the speaker's <strong>loudness wave</strong> and <strong>sound frequencies (FFT)</strong>. Flat cuts, missing high pitches, or distortion spikes can hint at edited or synthetic audio.
      </div>
      <div class="g-item nlp">
        <h3>03. Language (Amber)</h3>
        Reads the headline in <strong>English or Urdu</strong> to spot clickbait phrasing, then compares it with the spoken words to catch <strong>opposite meanings</strong> or <strong>changed numbers</strong>.
      </div>
      <div class="g-item fus">
        <h3>04. Final Score (0–100)</h3>
        Blends Vision + Language into one easy priority score. <strong>Agreement Boost (Synergy)</strong> adds extra points <em>only</em> when both detectors agree the content looks suspicious.
      </div>
    </div>
  </div>

  <div class="intro">
    <h1>Check videos, photos, audio, and headlines in one place</h1>
    <p>Each section uses its own color so you can read every clue at a glance.</p>
  </div>

  <main>
    <div>
      <!-- 01. COMPUTER VISION -->
      <section class="panel cv-panel">
        <div class="panel-top">
          <div>
            <div class="kicker cv">01 · Computer Vision (Eyes)</div>
            <h2>Video &amp; Photo Deepfake Check</h2>
            <p class="sub">Upload a face photo or short video — our FaceForensics++ AI checks for manipulation signs</p>
          </div>
          <div class="tabs" role="tablist">
            <button class="tab active" data-mode="original">Original</button>
            <button class="tab" data-mode="ela">Edit Heatmap</button>
            <button class="tab" data-mode="edge">Outline Map</button>
            <button class="tab" data-mode="blur">Sharpness Grid</button>
          </div>
        </div>
        <div class="panel-body">
          <div class="mode-explainer" id="modeExplainer">
            <strong>Original View:</strong> Shows your uploaded image or video frame untouched before applying visual forensic filters.
          </div>

          <div class="stage" id="stage">
            <div class="drop-hint" id="dropHint">
              <strong>Upload a Face Photo (JPG / PNG / WebP) or Short Video (MP4 / WebM)</strong>
              Videos automatically split into 4 snapshots so your PyTorch model can check each frame.
            </div>
            <canvas id="canvas" class="main-canvas" style="display:none;"></canvas>
          </div>

          <div id="frameStrip" class="frame-strip" style="display:none;"></div>

          <div class="controls">
            <input id="fileInput" type="file" accept="image/*,video/*" style="display:none;" />
            <button class="cv-btn" type="button" id="pickBtn">Upload Image or Video</button>
            <div style="flex:1; min-width:180px;">
              <div class="slider-label">
                <span>Heatmap Brightness (ELA)</span><span class="mono" id="elaLabel">24×</span>
              </div>
              <input id="elaRange" type="range" min="8" max="48" step="2" value="24" />
            </div>
          </div>

          <div class="metrics4">
            <div class="metric-cell t-cv">
              <div class="m-label">Deepfake Likelihood</div>
              <div class="m-val mono c-cv" id="mCnn">—</div>
              <div class="m-hint">0% real · 100% fake</div>
            </div>
            <div class="metric-cell t-teal">
              <div class="m-label">Compression Grid</div>
              <div class="m-val mono c-teal" id="mBlock">—</div>
              <div class="m-hint">Blocky 8×8 edit squares</div>
            </div>
            <div class="metric-cell t-nlp">
              <div class="m-label">Edit Difference (ELA)</div>
              <div class="m-val mono c-nlp" id="mEla">—</div>
              <div class="m-hint">Higher = uneven re-saving</div>
            </div>
            <div class="metric-cell t-aud">
              <div class="m-label">Frames Checked</div>
              <div class="m-val mono c-aud" id="mFrames">0</div>
              <div class="m-hint">Snapshots scored by AI</div>
            </div>
          </div>
        </div>
      </section>

      <!-- 02. SPEECH & AUDIO -->
      <section class="panel aud-panel">
        <div class="panel-top">
          <div>
            <div class="kicker aud">02 · Speech &amp; Audio (Ears)</div>
            <h2>Voice Loudness &amp; Frequency Check</h2>
            <p class="sub">Upload an audio clip or video with sound to inspect sudden cuts, loudness, and pitch bars</p>
          </div>
          <button class="aud-btn" type="button" id="audioPickBtn">Upload Audio Clip</button>
          <input id="audioInput" type="file" accept="audio/*,video/*" style="display:none;" />
        </div>
        <div class="panel-body">
          <div class="audio-grid">
            <div class="audio-box">
              <div class="audio-cap"><span>Loudness Wave (Time)</span><span class="mono" id="audioDur">—</span></div>
              <canvas id="waveCanvas" width="460" height="104"></canvas>
            </div>
            <div class="audio-box">
              <div class="audio-cap"><span>Sound Frequencies (FFT)</span><span class="mono" id="audioSpec">—</span></div>
              <canvas id="specCanvas" width="460" height="104"></canvas>
            </div>
          </div>
        </div>
      </section>

      <!-- 03. LANGUAGE & CONTRADICTION CHECK -->
      <section class="panel nlp-panel">
        <div class="panel-top">
          <div>
            <div class="kicker nlp">03 · Language &amp; Claims (Text)</div>
            <h2>Caption vs. Spoken Words Check</h2>
            <p class="sub">Detects sensational wording (English / Urdu) and catches contradictions against the transcript</p>
          </div>
          <span class="mono" style="font-size:12px; color:#92400e; font-weight:700;" id="langTag">Language: Ready</span>
        </div>
        <div class="panel-body">
          <div class="grid2">
            <div>
              <label for="caption">Post Caption / Headline</label>
              <textarea id="caption" dir="auto" placeholder="Paste headline or social-media caption here..."></textarea>
            </div>
            <div>
              <label for="transcript">What the Speaker Actually Said (Optional)</label>
              <textarea id="transcript" dir="auto" placeholder="Paste spoken transcript (English or Urdu) to compare..."></textarea>
            </div>
          </div>

          <div class="align-box" id="alignSummary">
            Paste a caption (and optional spoken words), then click <strong>Analyze Submission</strong> to check wording risk and contradictions.
          </div>

          <div class="controls">
            <button class="primary" id="analyzeBtn" type="button">Analyze Submission</button>
            <button class="ghost" id="sampleBtn" type="button">Load Demo Example</button>
            <button class="ghost" id="exportBtn" type="button">Save Report (.JSON)</button>
            <button class="danger-btn" id="clearBtn" type="button">Clear All</button>
          </div>
          <div class="err" id="err"></div>
        </div>
      </section>
    </div>

    <!-- 04. RIGHT STICKY EXPLAINABLE FINAL SCORE -->
    <aside class="sticky">
      <section class="panel fus-panel">
        <div class="panel-top">
          <div>
            <div class="kicker fus">04 · Final Combined Score</div>
            <h2>Overall Review Priority</h2>
            <p class="sub">0 = Very Low Risk · 100 = Review Urgently</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="gauge-wrap">
            <svg viewBox="0 0 240 138" style="width:100%; max-width:270px;">
              <defs>
                <linearGradient id="gLow" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stop-color="#059669" /><stop offset="100%" stop-color="#10b981" />
                </linearGradient>
                <linearGradient id="gMid" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stop-color="#f59e0b" /><stop offset="100%" stop-color="#ea580c" />
                </linearGradient>
                <linearGradient id="gHigh" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stop-color="#db2777" /><stop offset="100%" stop-color="#e11d48" />
                </linearGradient>
              </defs>
              <path d="M 32 110 A 88 88 0 0 1 208 110" fill="none" stroke="#ebe9e3" stroke-width="16" stroke-linecap="round" />
              <path id="gaugeArc" d="M 32 110 A 88 88 0 0 1 208 110" fill="none" stroke="url(#gLow)" stroke-width="16" stroke-linecap="round" stroke-dasharray="276.5" stroke-dashoffset="276.5" style="transition:stroke-dashoffset 0.35s ease;" />
              <text x="18" y="130" font-size="10" fill="#71717a" class="mono">0</text>
              <text x="199" y="130" font-size="10" fill="#71717a" class="mono">100</text>
              <text id="scoreText" x="120" y="88" text-anchor="middle" font-size="40" font-weight="700" fill="#18181b" class="mono">—</text>
              <text x="120" y="108" text-anchor="middle" font-size="11" fill="#71717a" class="mono" id="modeBadge">Ready to analyze</text>
            </svg>
            <div class="tier-label" id="tierText">Waiting for input</div>
          </div>

          <div class="bar">
            <div id="barT" style="width:0%; background:linear-gradient(90deg,#f59e0b,#ea580c);"></div>
            <div id="barV" style="width:0%; background:linear-gradient(90deg,#059669,#14b8a6);"></div>
            <div id="barS" style="width:0%; background:linear-gradient(90deg,#9333ea,#db2777);"></div>
          </div>
          <div class="legend">
            <span><span class="leg-dot" style="background:#ea580c;"></span>Caption</span>
            <span><span class="leg-dot" style="background:#059669;"></span>Visual AI</span>
            <span><span class="leg-dot" style="background:#db2777;"></span>Agreement Boost</span>
          </div>

          <div class="metrics4" style="grid-template-columns:repeat(3,1fr); gap:10px;">
            <div class="metric-cell t-nlp">
              <div class="m-label">Caption Risk</div>
              <div class="m-val mono c-nlp" id="pT" style="font-size:17px;">—</div>
              <div class="m-hint">Text AI</div>
            </div>
            <div class="metric-cell t-cv">
              <div class="m-label">Visual Risk</div>
              <div class="m-val mono c-cv" id="pV" style="font-size:17px;">—</div>
              <div class="m-hint">Image AI</div>
            </div>
            <div class="metric-cell t-rose">
              <div class="m-label">Boost</div>
              <div class="m-val mono c-rose" id="syn" style="font-size:17px;">—</div>
              <div class="m-hint">Both agree</div>
            </div>
          </div>

          <div class="formula mono" id="formula">Exact math equation will appear here after you click "Analyze Submission".</div>
          <p class="sub" id="action" style="margin-top:11px; color:#18181b; font-weight:600; line-height:1.5;"></p>

          <div style="margin-top:16px; padding-top:14px; border-top:1px solid var(--line);">
            <div class="slider-label">
              <span>Trust Balance (Caption vs. Visual AI)</span><span class="mono" id="wLabel">50% / 50%</span>
            </div>
            <input id="wText" type="range" min="10" max="90" step="5" value="50" />
            <div class="slider-label" style="margin-top:12px;">
              <span>Agreement Boost Strength (Synergy γ)</span><span class="mono" id="gLabel">0.10</span>
            </div>
            <input id="gamma" type="range" min="0" max="0.25" step="0.01" value="0.10" />
          </div>

          <div class="explain-mini">
            <strong>What is "Agreement Boost (Synergy)"?</strong><br />
            If <em>only</em> the photo looks fake or <em>only</em> the headline sounds sensational, you get +0 boost. When <strong>both</strong> look suspicious (&gt; 50%), extra warning points are added so obvious fakes rise to the top.
          </div>

          <div class="notice">
            <strong>Honest Decision Support:</strong> TruthGuard AI highlights suspicious clues to help a human decide — it is never an automatic authority on truth.
          </div>
        </div>
      </section>
    </aside>
  </main>

  <video id="hiddenVideo" muted playsinline style="display:none;"></video>

  <script>
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const fileInput = document.getElementById('fileInput');
    const audioInput = document.getElementById('audioInput');
    const elaRange = document.getElementById('elaRange');
    const hiddenVideo = document.getElementById('hiddenVideo');

    const MODE_TEXT = {
      original: '<strong>Original View:</strong> Shows your uploaded image or video frame untouched before applying visual forensic filters.',
      ela: '<strong>Edit Heatmap (ELA):</strong> Re-saves the photo to compare changes. Bright orange/red patches mean areas that behaved differently and may be edited or pasted.',
      edge: '<strong>Outline Map (Sobel Edges):</strong> Highlights sharp lines and face borders. Unnatural cut-outs or blended jawlines often stand out here.',
      blur: '<strong>Sharpness Grid (4×4):</strong> Measures sharpness inside 16 squares (S score). Red low-number squares over a sharp background can indicate face-swap blurring.',
    };

    let frameDataUrls = [];
    let sourceImg = null;
    let viewMode = 'original';
    let lastResult = null;
    let lastPixelMetrics = null;
    let lastAudioMetrics = null;
    let renderToken = 0;

    function drawAudioGrid(c, cCtx) {
      cCtx.fillStyle = '#faf9f7';
      cCtx.fillRect(0, 0, c.width, c.height);
      cCtx.strokeStyle = '#e7e4dc';
      cCtx.lineWidth = 1;
      for (const y of [0.25, 0.5, 0.75]) {
        cCtx.beginPath();
        cCtx.moveTo(0, Math.round(c.height * y) + 0.5);
        cCtx.lineTo(c.width, Math.round(c.height * y) + 0.5);
        cCtx.stroke();
      }
    }

    function clearAudioCanvases() {
      const wc = document.getElementById('waveCanvas');
      drawAudioGrid(wc, wc.getContext('2d'));
      const sc = document.getElementById('specCanvas');
      drawAudioGrid(sc, sc.getContext('2d'));
      document.getElementById('audioDur').textContent = '—';
      document.getElementById('audioSpec').textContent = '—';
      lastAudioMetrics = null;
    }

    // Paint clean light-mode audio grids immediately on load
    clearAudioCanvases();

    document.getElementById('guideToggle').onclick = () => {
      document.getElementById('guideDrawer').classList.toggle('open');
    };
    document.getElementById('pickBtn').onclick = () => fileInput.click();
    document.getElementById('audioPickBtn').onclick = () => audioInput.click();

    document.getElementById('sampleBtn').onclick = () => {
      document.getElementById('caption').value = 'BREAKING!! Officials CONFIRMED a 500 million emergency freeze tomorrow!! Share immediately before deleted!!!';
      document.getElementById('transcript').value = 'The committee denied any emergency freeze and stated the 50 million proposal remains under routine review.';
      document.getElementById('err').textContent = '';
    };

    document.querySelectorAll('.tab').forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        viewMode = btn.dataset.mode;
        document.getElementById('modeExplainer').innerHTML = MODE_TEXT[viewMode] || '';
        renderForensicCanvas();
      };
    });

    elaRange.oninput = () => {
      document.getElementById('elaLabel').textContent = elaRange.value + '×';
      renderForensicCanvas();
    };
    document.getElementById('wText').oninput = e => {
      const wt = Number(e.target.value);
      document.getElementById('wLabel').textContent = `${wt}% / ${100 - wt}%`;
    };
    document.getElementById('gamma').oninput = e => {
      document.getElementById('gLabel').textContent = Number(e.target.value).toFixed(2);
    };

    function showPreviewImage(dataUrl) {
      const img = new Image();
      img.onload = () => {
        sourceImg = img;
        document.getElementById('dropHint').style.display = 'none';
        canvas.style.display = 'block';
        renderForensicCanvas();
      };
      img.src = dataUrl;
    }

    function renderFrameStrip(urls, scores = null) {
      const strip = document.getElementById('frameStrip');
      if (!urls.length) { strip.style.display = 'none'; strip.innerHTML = ''; return; }
      strip.style.display = 'grid';
      strip.innerHTML = '';
      urls.forEach((url, i) => {
        const card = document.createElement('div');
        card.className = 'frame-card';
        const pText = scores && scores[i] !== undefined ? (scores[i] * 100).toFixed(1) + '% fake' : 'Ready';
        const pColor = scores && scores[i] !== undefined ? (scores[i] >= 0.65 ? '#be123c' : scores[i] >= 0.4 ? '#b45309' : '#047857') : '#52525b';
        card.innerHTML = `<img src="${url}" alt="Frame ${i+1}" /><div class="frame-meta"><span class="mono">F${i+1}</span><span class="mono" style="color:${pColor};font-weight:700;">${pText}</span></div>`;
        card.onclick = () => showPreviewImage(url);
        strip.appendChild(card);
      });
    }

    async function extractVideoFrames(file) {
      const url = URL.createObjectURL(file);
      hiddenVideo.src = url;
      await new Promise((res, rej) => {
        hiddenVideo.onloadedmetadata = res;
        hiddenVideo.onerror = () => rej(new Error('Could not decode this video format in the browser.'));
      });
      const dur = Math.max(hiddenVideo.duration || 1, 0.2);
      const frac = [0.15, 0.38, 0.62, 0.85];
      const extracted = [];
      const tmp = document.createElement('canvas');
      const scale = Math.min(1, 640 / Math.max(hiddenVideo.videoWidth || 640, 1));
      tmp.width = Math.max(128, Math.round((hiddenVideo.videoWidth || 640) * scale));
      tmp.height = Math.max(96, Math.round((hiddenVideo.videoHeight || 360) * scale));
      const tCtx = tmp.getContext('2d', { willReadFrequently: true });

      for (const f of frac) {
        hiddenVideo.currentTime = Math.min(dur - 0.05, dur * f);
        await new Promise(res => { hiddenVideo.onseeked = res; });
        tCtx.drawImage(hiddenVideo, 0, 0, tmp.width, tmp.height);
        extracted.push(tmp.toDataURL('image/jpeg', 0.90));
      }
      URL.revokeObjectURL(url);
      return extracted;
    }

    async function decodeAudioVisuals(file) {
      clearAudioCanvases();
      try {
        const buf = await file.arrayBuffer();
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return;
        const ac = new AC();
        const audio = await ac.decodeAudioData(buf);
        const samples = audio.getChannelData(0);
        document.getElementById('audioDur').textContent = `${audio.duration.toFixed(2)}s · ${audio.sampleRate}Hz`;

        const wc = document.getElementById('waveCanvas');
        const wCtx = wc.getContext('2d');
        drawAudioGrid(wc, wCtx);
        const grad = wCtx.createLinearGradient(0, 0, wc.width, 0);
        grad.addColorStop(0, '#7e22ce');
        grad.addColorStop(0.5, '#db2777');
        grad.addColorStop(1, '#ea580c');
        wCtx.strokeStyle = grad;
        wCtx.lineWidth = 1.7;
        wCtx.beginPath();
        const step = Math.max(1, Math.floor(samples.length / wc.width));
        let rmsSum = 0, clipCount = 0;
        for (let i = 0; i < samples.length; i++) {
          rmsSum += samples[i] * samples[i];
          if (Math.abs(samples[i]) > 0.98) clipCount++;
        }
        const rms = Math.sqrt(rmsSum / Math.max(samples.length, 1));
        for (let x = 0; x < wc.width; x++) {
          let mn = 1, mx = -1;
          for (let j = 0; j < step; j++) {
            const v = samples[x * step + j] || 0;
            if (v < mn) mn = v; if (v > mx) mx = v;
          }
          wCtx.moveTo(x, (1 - mx) * wc.height * 0.5);
          wCtx.lineTo(x, (1 - mn) * wc.height * 0.5);
        }
        wCtx.stroke();

        const sc = document.getElementById('specCanvas');
        const sCtx = sc.getContext('2d');
        drawAudioGrid(sc, sCtx);
        const N = 128;
        const start = Math.max(0, Math.floor(samples.length / 2) - N / 2);
        const mags = [];
        for (let k = 0; k < N / 2; k++) {
          let re = 0, im = 0;
          for (let n = 0; n < N; n++) {
            const ang = (2 * Math.PI * k * n) / N;
            const win = 0.5 * (1 - Math.cos((2 * Math.PI * n) / (N - 1)));
            const v = (samples[start + n] || 0) * win;
            re += v * Math.cos(ang); im -= v * Math.sin(ang);
          }
          mags.push(Math.hypot(re, im));
        }
        const maxM = Math.max(...mags, 1e-5);
        const bw = sc.width / mags.length;
        mags.forEach((m, i) => {
          const h = (m / maxM) * (sc.height - 8);
          const hue = 278 + (i / mags.length) * 105; // Plum -> Berry -> Tangerine (zero blue!)
          sCtx.fillStyle = `hsl(${hue % 360}, 78%, 50%)`;
          sCtx.fillRect(i * bw + 1, sc.height - h, Math.max(2, bw - 2), h);
        });
        document.getElementById('audioSpec').textContent = `Vol ${(rms*100).toFixed(1)}% · Clip ${clipCount}`;
        lastAudioMetrics = { durationSec: Number(audio.duration.toFixed(2)), sampleRate: audio.sampleRate, rms: Number(rms.toFixed(4)), clipCount };
        await ac.close();
      } catch (_) {
        document.getElementById('audioSpec').textContent = 'No sound track found';
      }
    }

    fileInput.onchange = async () => {
      const f = fileInput.files[0];
      if (!f) return;
      document.getElementById('err').textContent = '';
      if (f.type.startsWith('video/')) {
        try {
          frameDataUrls = await extractVideoFrames(f);
          showPreviewImage(frameDataUrls[0]);
          renderFrameStrip(frameDataUrls, null);
          document.getElementById('mFrames').textContent = String(frameDataUrls.length);
          decodeAudioVisuals(f);
        } catch (e) { document.getElementById('err').textContent = e.message; }
      } else {
        const r = new FileReader();
        r.onload = () => {
          frameDataUrls = [r.result];
          showPreviewImage(r.result);
          renderFrameStrip([], null);
          document.getElementById('mFrames').textContent = '1';
        };
        r.readAsDataURL(f);
      }
    };

    audioInput.onchange = () => {
      const f = audioInput.files[0];
      if (f) decodeAudioVisuals(f);
    };

    function heatColor(v) {
      v = Math.max(0, Math.min(1, v));
      // Emerald/Ivory low -> Amber mid -> Berry/Crimson high (zero dark blue!)
      if (v < 0.45) {
        const t = v / 0.45;
        return [240 + 5 * t, 245 - 87 * t, 240 - 229 * t];
      }
      const t = (v - 0.45) / 0.55;
      return [245 - 20 * t, 158 - 129 * t, 11 + 61 * t];
    }

    function renderForensicCanvas() {
      if (!sourceImg) return;
      const myToken = ++renderToken;
      const scale = Math.min(1, 640 / Math.max(sourceImg.width, 1));
      const w = Math.max(64, Math.round(sourceImg.width * scale));
      const h = Math.max(64, Math.round(sourceImg.height * scale));
      canvas.width = w; canvas.height = h;
      const tmp = document.createElement('canvas'); tmp.width = w; tmp.height = h;
      const tCtx = tmp.getContext('2d', { willReadFrequently: true });
      tCtx.drawImage(sourceImg, 0, 0, w, h);
      const src = tCtx.getImageData(0, 0, w, h); const px = src.data;

      const gray = new Uint8ClampedArray(w * h);
      for (let i = 0; i < w * h; i++) gray[i] = Math.round(0.299 * px[i*4] + 0.587 * px[i*4+1] + 0.114 * px[i*4+2]);

      let bd = 0, bc = 0, id = 0, ic = 0;
      for (let y = 1; y < h; y++) for (let x = 1; x < w; x++) {
        const dx = Math.abs(gray[y*w+x] - gray[y*w+x-1]);
        if (x % 8 === 0) { bd += dx; bc++; } else { id += dx; ic++; }
      }
      const blockiness = Math.max(0, Math.min(1, ((bd / Math.max(bc,1)) / Math.max(id / Math.max(ic,1), 1) - 0.96) / 0.55));
      document.getElementById('mBlock').textContent = Math.round(blockiness * 100) + '%';

      const reImg = new Image();
      reImg.onload = () => {
        if (myToken !== renderToken || !sourceImg) return;
        const rc = document.createElement('canvas'); rc.width = w; rc.height = h;
        const rCtx = rc.getContext('2d', { willReadFrequently: true });
        rCtx.drawImage(reImg, 0, 0, w, h);
        const rePx = rCtx.getImageData(0, 0, w, h).data;
        let sumE = 0;
        const amp = Number(elaRange.value);

        if (viewMode === 'original') {
          ctx.putImageData(src, 0, 0);
          for (let i = 0; i < w*h; i++) sumE += (Math.abs(px[i*4]-rePx[i*4])+Math.abs(px[i*4+1]-rePx[i*4+1])+Math.abs(px[i*4+2]-rePx[i*4+2]))/3;
        } else if (viewMode === 'ela') {
          const out = ctx.createImageData(w, h);
          for (let i = 0; i < w*h; i++) {
            const e = (Math.abs(px[i*4]-rePx[i*4])+Math.abs(px[i*4+1]-rePx[i*4+1])+Math.abs(px[i*4+2]-rePx[i*4+2]))/3;
            sumE += e;
            const [r, g, b] = heatColor(Math.min(1, e * amp / 255));
            out.data[i*4]=r; out.data[i*4+1]=g; out.data[i*4+2]=b; out.data[i*4+3]=255;
          }
          ctx.putImageData(out, 0, 0);
        } else if (viewMode === 'edge') {
          const out = ctx.createImageData(w, h);
          for (let y = 1; y < h-1; y++) for (let x = 1; x < w-1; x++) {
            const i = y*w+x;
            sumE += (Math.abs(px[i*4]-rePx[i*4])+Math.abs(px[i*4+1]-rePx[i*4+1])+Math.abs(px[i*4+2]-rePx[i*4+2]))/3;
            const gx = -gray[i-w-1]+gray[i-w+1]-2*gray[i-1]+2*gray[i+1]-gray[i+w-1]+gray[i+w+1];
            const gy = -gray[i-w-1]-2*gray[i-w]-gray[i-w+1]+gray[i+w-1]+2*gray[i+w]+gray[i+w+1];
            const m = Math.min(1, Math.hypot(gx, gy) / 180);
            // Crisp dark-emerald ink on clean ivory paper
            out.data[i*4]=Math.round(248 - m * 238);
            out.data[i*4+1]=Math.round(248 - m * 120);
            out.data[i*4+2]=Math.round(245 - m * 165);
            out.data[i*4+3]=255;
          }
          ctx.putImageData(out, 0, 0);
        } else {
          ctx.putImageData(src, 0, 0);
          for (let i = 0; i < w*h; i++) sumE += (Math.abs(px[i*4]-rePx[i*4])+Math.abs(px[i*4+1]-rePx[i*4+1])+Math.abs(px[i*4+2]-rePx[i*4+2]))/3;
          const cw = w / 4, ch = h / 4;
          for (let gy = 0; gy < 4; gy++) for (let gx = 0; gx < 4; gx++) {
            let sum = 0, sumSq = 0, n = 0;
            const y0 = Math.floor(gy * ch) + 1, y1 = Math.min(h - 1, Math.floor((gy + 1) * ch) - 1);
            const x0 = Math.floor(gx * cw) + 1, x1 = Math.min(w - 1, Math.floor((gx + 1) * cw) - 1);
            for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) {
              const idx = y * w + x;
              const lap = 4 * gray[idx] - gray[idx-1] - gray[idx+1] - gray[idx-w] - gray[idx+w];
              sum += lap; sumSq += lap * lap; n++;
            }
            const mean = sum / Math.max(n, 1);
            const variance = Math.max(0, sumSq / Math.max(n, 1) - mean * mean);
            const sharp = Math.min(100, Math.round(Math.sqrt(variance) * 1.4));
            ctx.fillStyle = sharp < 18 ? 'rgba(225,29,72,0.28)' : sharp < 35 ? 'rgba(217,119,6,0.20)' : 'rgba(5,150,105,0.12)';
            ctx.fillRect(gx * cw, gy * ch, cw, ch);
            ctx.strokeStyle = 'rgba(255,255,255,0.85)';
            ctx.lineWidth = 1.5;
            ctx.strokeRect(gx * cw, gy * ch, cw, ch);
            ctx.fillStyle = 'rgba(255,255,255,0.90)';
            ctx.fillRect(gx * cw + 6, gy * ch + 6, 44, 18);
            ctx.fillStyle = sharp < 18 ? '#be123c' : sharp < 35 ? '#b45309' : '#047857';
            ctx.font = 'bold 11px "JetBrains Mono", ui-monospace, monospace';
            ctx.fillText(`S:${sharp}`, gx * cw + 11, gy * ch + 19);
          }
        }
        const meanE = (sumE / Math.max(w*h, 1)).toFixed(2);
        document.getElementById('mEla').textContent = meanE;
        lastPixelMetrics = { blockiness: Number(blockiness.toFixed(3)), elaMean: Number(meanE), width: sourceImg.width, height: sourceImg.height };
      };
      reImg.src = tmp.toDataURL('image/jpeg', 0.72);
    }

    function analyzeAlignment(cap, tx) {
      const hasUrdu = /[\u0600-\u06FF]/.test(cap + ' ' + tx);
      const hasLatin = /[A-Za-z]/.test(cap + ' ' + tx);
      const lang = hasUrdu && hasLatin ? 'Bilingual (Urdu + English)' : hasUrdu ? 'Urdu' : 'English';
      document.getElementById('langTag').textContent = 'Language: ' + lang;

      if (!tx.trim()) {
        return `<div>Detected <strong>${lang}</strong> caption. Add the speaker's transcript to catch opposite words or changed numbers.</div>`;
      }
      const stop = new Set(['the','a','an','and','or','in','on','at','to','for','of','is','are','was','were','that','this','any','under','will','be','by','from','کہ','کا','کی','کے','میں','ہے','ہیں','اور']);
      const tok = s => (s.toLowerCase().match(/[\u0600-\u06FF]+|[a-z0-9']+/g) || []).filter(w => !stop.has(w));
      const cSet = new Set(tok(cap)), tSet = new Set(tok(tx));
      let inter = 0; cSet.forEach(w => { if (tSet.has(w)) inter++; });
      const cov = cSet.size ? Math.round((inter / cSet.size) * 100) : 0;
      const neg = w => ['not','no','never','denied','false','fake','نہیں','انکار','غلط'].some(n => w.toLowerCase().includes(n));
      const shift = neg(cap) !== neg(tx);
      const cNums = (cap.match(/\d+/g) || []), tNums = new Set(tx.match(/\d+/g) || []);
      const numMiss = cNums.filter(n => !tNums.has(n));
      return `<div><strong>${lang}</strong> · Shared words: <span class="mono" style="font-weight:700;">${cov}%</span></div>` +
        `<div class="flag-row">` +
        (shift ? `<span class="flag bad">Opposite Meaning (Confirmed vs. Denied)</span>` : `<span class="flag ok">Meaning Matches</span>`) +
        (numMiss.length ? `<span class="flag warn">Different Numbers: ${numMiss.join(', ')}</span>` : `<span class="flag ok">Numbers Match</span>`) +
        (cov < 40 ? `<span class="flag warn">Few Shared Words</span>` : `<span class="flag ok">Words Match Well</span>`) +
        `</div>`;
    }

    // COMPLETE RESET — clears EVERY input, canvas, audio plot, badge, metric, slider, bar, and verdict!
    document.getElementById('clearBtn').onclick = () => {
      renderToken++;
      document.getElementById('caption').value = '';
      document.getElementById('transcript').value = '';
      fileInput.value = '';
      audioInput.value = '';
      hiddenVideo.removeAttribute('src');
      hiddenVideo.load();
      frameDataUrls = [];
      sourceImg = null;
      lastResult = null;
      lastPixelMetrics = null;

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      canvas.width = 0; canvas.height = 0;
      canvas.style.display = 'none';
      document.getElementById('dropHint').style.display = 'block';
      renderFrameStrip([], null);

      viewMode = 'original';
      document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.mode === 'original'));
      document.getElementById('modeExplainer').innerHTML = MODE_TEXT.original;

      elaRange.value = '24';
      document.getElementById('elaLabel').textContent = '24×';
      document.getElementById('wText').value = '50';
      document.getElementById('wLabel').textContent = '50% / 50%';
      document.getElementById('gamma').value = '0.10';
      document.getElementById('gLabel').textContent = '0.10';

      document.getElementById('mCnn').textContent = '—';
      document.getElementById('mBlock').textContent = '—';
      document.getElementById('mEla').textContent = '—';
      document.getElementById('mFrames').textContent = '0';

      clearAudioCanvases();

      document.getElementById('langTag').textContent = 'Language: Ready';
      document.getElementById('alignSummary').innerHTML = 'Paste a caption (and optional spoken words), then click <strong>Analyze Submission</strong> to check wording risk and contradictions.';

      const arc = document.getElementById('gaugeArc');
      arc.style.strokeDashoffset = '276.5';
      arc.setAttribute('stroke', 'url(#gLow)');
      document.getElementById('scoreText').textContent = '—';
      document.getElementById('modeBadge').textContent = 'Ready to analyze';
      const tier = document.getElementById('tierText');
      tier.textContent = 'Waiting for input';
      tier.style.color = 'var(--muted)';
      tier.style.background = '#f4f4f1';

      document.getElementById('barT').style.width = '0%';
      document.getElementById('barV').style.width = '0%';
      document.getElementById('barS').style.width = '0%';
      document.getElementById('pT').textContent = '—';
      document.getElementById('pV').textContent = '—';
      document.getElementById('syn').textContent = '—';
      document.getElementById('formula').textContent = 'Exact math equation will appear here after you click "Analyze Submission".';
      document.getElementById('action').textContent = '';
      document.getElementById('err').textContent = '';
    };

    document.getElementById('exportBtn').onclick = () => {
      const payload = {
        exportedAt: new Date().toISOString(),
        visualModel: document.getElementById('activeModelChip').textContent,
        result: lastResult,
        pixelMetrics: lastPixelMetrics,
        audioMetrics: lastAudioMetrics,
        caption: document.getElementById('caption').value,
        transcript: document.getElementById('transcript').value,
      };
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }));
      a.download = `truthguard_report_${Date.now()}.json`;
      a.click();
    };

    document.getElementById('analyzeBtn').onclick = async () => {
      const err = document.getElementById('err'); err.textContent = '';
      const btn = document.getElementById('analyzeBtn');
      const cap = document.getElementById('caption').value.trim();
      const tx = document.getElementById('transcript').value.trim();
      if (!cap && !frameDataUrls.length) {
        err.textContent = 'Please upload a photo/video or type a caption first.';
        return;
      }

      document.getElementById('alignSummary').innerHTML = analyzeAlignment(cap, tx);
      btn.disabled = true; btn.textContent = 'Analyzing...';
      try {
        const res = await fetch('/api/analyze', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text: cap,
            image_data_urls: frameDataUrls,
            text_weight: Number(document.getElementById('wText').value) / 100,
            synergy_gamma: Number(document.getElementById('gamma').value),
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Analysis failed');
        lastResult = data;
        if (frameDataUrls.length > 1 && Array.isArray(data.frame_probabilities)) {
          renderFrameStrip(frameDataUrls, data.frame_probabilities);
        }

        const arc = document.getElementById('gaugeArc');
        const score = Math.max(0, Math.min(100, data.final_score));
        arc.style.strokeDashoffset = (276.5 * (1 - score / 100)).toFixed(1);
        arc.setAttribute('stroke', score >= 65 ? 'url(#gHigh)' : score >= 35 ? 'url(#gMid)' : 'url(#gLow)');
        document.getElementById('scoreText').textContent = score.toFixed(1);
        document.getElementById('modeBadge').textContent = data.mode.replace('_', ' ');

        const tier = document.getElementById('tierText');
        tier.textContent = data.risk_tier;
        if (score >= 65) { tier.style.color = '#be123c'; tier.style.background = '#ffe4e6'; }
        else if (score >= 35) { tier.style.color = '#92400e'; tier.style.background = '#fef3c7'; }
        else { tier.style.color = '#065f46'; tier.style.background = '#d1fae5'; }

        document.getElementById('barT').style.width = `${Math.min(100, data.text_contribution)}%`;
        document.getElementById('barV').style.width = `${Math.min(100, data.image_contribution)}%`;
        document.getElementById('barS').style.width = `${Math.min(100, data.synergy_bonus)}%`;
        document.getElementById('pT').textContent = data.text_probability === null ? '—' : `${(data.text_probability * 100).toFixed(1)}%`;
        document.getElementById('pV').textContent = data.image_probability === null ? '—' : `${(data.image_probability * 100).toFixed(1)}%`;
        document.getElementById('mCnn').textContent = data.image_probability === null ? '—' : `${(data.image_probability * 100).toFixed(1)}%`;
        document.getElementById('syn').textContent = `+${data.synergy_bonus.toFixed(1)}`;
        document.getElementById('formula').textContent = data.formula_text;
        document.getElementById('action').textContent = data.recommended_action;
      } catch (e) {
        err.textContent = e.message;
      } finally {
        btn.disabled = false; btn.textContent = 'Analyze Submission';
      }
    };
  </script>
</body>
</html>
"""


class ModelBundle:
    """Loads saved PyTorch checkpoints once at startup with auto-architecture detection."""

    def __init__(self) -> None:
        self.cfg = DEFAULT_CONFIG
        self.device = _configure_safe_cpu()
        self.text_pipeline = TextPipeline.load(str(self.cfg.paths.text_vectorizer))
        input_dim = self.cfg.text.svd_components + self.cfg.text.linguistic_features
        self.text_model = TextMisinformationMLP(
            input_dim=input_dim,
            hidden_dims=self.cfg.text.hidden_dims,
            dropout=self.cfg.text.dropout,
        )
        self.text_model.load_state_dict(torch.load(self.cfg.paths.text_checkpoint, map_location=self.device))
        self.text_model.to(self.device).eval()

        self.image_model, self.image_spec = load_visual_model(
            self.cfg.paths.image_checkpoint,
            device=self.device,
            base_channels=self.cfg.image.base_channels,
            dropout=self.cfg.image.dropout,
        )
        pretty_arch = "EfficientNet-B0" if self.image_spec.arch == "efficientnet_b0" else "Compact CNN"
        mode_tag = "RGB" if self.image_spec.in_channels == 3 else "Gray"
        self.model_badge = f"{pretty_arch} · {self.image_spec.image_size}×{self.image_spec.image_size} {mode_tag}"
        print(f"[TruthGuard AI] Loaded visual model: {self.model_badge} ({self.image_spec.dataset_label})", flush=True)

    def _score_data_url(self, data_url: str) -> float:
        raw_b64 = data_url.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        with Image.open(io.BytesIO(img_bytes)) as img:
            tensor = preprocess_pil_image(
                img,
                image_size=self.image_spec.image_size,
                in_channels=self.image_spec.in_channels,
            ).to(self.device)
        return float(self.image_model.predict_proba(tensor).item())

    def predict(
        self,
        text: Optional[str],
        image_data_urls: list[str],
        text_weight: float = 0.50,
        synergy_gamma: float = 0.10,
    ) -> dict:
        p_text: Optional[float] = None
        p_image: Optional[float] = None
        frame_probs: list[float] = []

        if text and text.strip():
            feats = self.text_pipeline.transform([text.strip()])
            t_in = torch.tensor(feats, dtype=torch.float32, device=self.device)
            p_text = float(self.text_model.predict_proba(t_in).item())

        valid_urls = [u for u in image_data_urls if isinstance(u, str) and "," in u][:6]
        if valid_urls:
            frame_probs = [self._score_data_url(u) for u in valid_urls]
            p_image = 0.65 * (sum(frame_probs) / len(frame_probs)) + 0.35 * max(frame_probs)

        wt = max(0.05, min(0.95, float(text_weight)))
        gamma = max(0.0, min(0.25, float(synergy_gamma)))
        fusion_cfg = FusionConfig(
            text_weight=wt,
            image_weight=1.0 - wt,
            synergy_gamma=gamma,
            agreement_threshold=self.cfg.fusion.agreement_threshold,
            low_max=self.cfg.fusion.low_max,
            moderate_max=self.cfg.fusion.moderate_max,
        )
        out = asdict(calculate_final_risk(p_text, p_image, fusion_cfg))
        out["frame_probabilities"] = [round(p, 4) for p in frame_probs]
        out["visual_model"] = asdict(self.image_spec)
        return out


def make_handler(bundle: ModelBundle):
    rendered_html = HTML_PAGE.replace("__MODEL_LABEL__", bundle.model_badge).encode("utf-8")

    class TruthGuardHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.end_headers()
                self.wfile.write(rendered_html)
                return
            if self.path == "/health":
                self._send_json({"status": "ok", "device": str(bundle.device), "visual_model": bundle.model_badge})
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/analyze":
                self._send_json({"error": "Not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                urls = data.get("image_data_urls")
                if not isinstance(urls, list):
                    single = data.get("image_data_url")
                    urls = [single] if single else []
                result = bundle.predict(
                    text=data.get("text"),
                    image_data_urls=urls,
                    text_weight=data.get("text_weight", 0.50),
                    synergy_gamma=data.get("synergy_gamma", 0.10),
                )
                self._send_json(result)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": f"Server error: {exc}"}, status=500)

        def log_message(self, fmt: str, *args) -> None:
            print(f"[Server] {fmt % args}", flush=True)

    return TruthGuardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TruthGuard AI local forensic web server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print("[TruthGuard AI] Loading PyTorch models from artifacts/...", flush=True)
    bundle = ModelBundle()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bundle))
    print(f"[TruthGuard AI] Forensic Studio live at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[TruthGuard AI] Server stopped.", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()