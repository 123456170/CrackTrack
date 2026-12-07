"""
CrackTrack (CV-09) — Infrastructure crack-growth tracking with 3D-registered drone inspections.
Single-file Streamlit console. 100% synthetic seeded data, CPU-only, offline, no API keys.

Run (Windows / VS Code):
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import math
import sqlite3
import time
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as st_components
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.filters import sato
from skimage.measure import label as cc_label
from skimage.morphology import (binary_closing, binary_dilation, disk,
                                remove_small_objects, skeletonize)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- palette ---
BG = "#0B1220"; SURF = "#111A2E"; SURF2 = "#16223A"; LINE = "#22304F"
INK = "#EDE9E0"; MUTE = "#8B93A7"
AMBER = "#FFB020"; CYAN = "#2DD4FF"; MAGENTA = "#FF5CF0"; GREEN = "#7CE38B"
RUST = "#E8703A"; VIOLET = "#9D7BFF"; RED = "#FF4D4D"; BLUE = "#4D7CFF"
CHART_HUES = [AMBER, CYAN, MAGENTA, GREEN, RUST, VIOLET, RED, BLUE]
DASHES = ["solid", "dash", "dot", "dashdot"]

W, H = 768, 512
MM_W, MM_H = 96.0, 64.0
GSD0 = MM_W / W
TARGET_BASELINE_MM = 84.0
SERVICE_LIMIT_MM = 0.30
FW, FH = 800, 450
DB_PATH = "cracktrack_demo.db"

try:
    ADAPTIVE_PALETTE = Image.Palette.ADAPTIVE
except AttributeError:
    ADAPTIVE_PALETTE = getattr(Image, "ADAPTIVE", 1)
CMAP_MAGMA = plt.cm.magma

VISITS = [
    {"label": "2023 · V1", "date": "2023-05-12", "years": 0.00},
    {"label": "2024 · V2", "date": "2024-05-03", "years": 0.98},
    {"label": "2025 · V3", "date": "2025-04-28", "years": 1.96},
    {"label": "2026 · V4", "date": "2026-04-19", "years": 2.94},
]

SITES: dict[str, dict[str, Any]] = {
    "RVS": {
        "name": "Riverside Viaduct — Pier P3",
        "kind": "Bridge pier · Ø1.2 m cylindrical shaft",
        "owner": "County Transport Agency", "seed_off": 0, "prefix": "C",
        "texture": "pier", "env": [
            dict(bright=1.00, gamma=1.00, blur=0.3, noise=2.0, theta=0.0, tx=0.0, ty=0.0, scale=1.000),
            dict(bright=1.12, gamma=0.90, blur=0.7, noise=3.0, theta=1.6, tx=3.0, ty=-2.0, scale=1.006),
            dict(bright=0.86, gamma=1.10, blur=0.3, noise=2.5, theta=-1.2, tx=-2.0, ty=2.5, scale=0.994),
            dict(bright=1.02, gamma=0.98, blur=0.4, noise=2.0, theta=2.2, tx=2.0, ty=1.0, scale=1.010),
        ],
        "cracks": [
            dict(pts=[(18, 50), (30, 42), (44, 33), (58, 25), (70, 18)], widths=[0.30, 0.36, 0.43, 0.50],
                 grow=[0, 1.5, 3.0, 4.5], appear=0, branch=True, element="P3 Shaft", crit=1.00),
            dict(pts=[(12, 14), (26, 12), (40, 13), (52, 11)], widths=[0.22, 0.25, 0.28, 0.31],
                 grow=[0, 0.8, 1.6, 2.4], appear=0, branch=False, element="P3 Cap", crit=0.85),
            dict(pts=[(80, 12), (79, 26), (81, 40)], widths=[0.12, 0.125, 0.13, 0.14],
                 grow=[0, 0.3, 0.6, 0.9], appear=0, branch=False, element="P3 Shaft", crit=1.00),
            dict(pts=[(55, 48), (62, 52), (68, 55)], widths=[None, None, 0.18, 0.22],
                 grow=[0, 0, 0, 1.0], appear=2, branch=False, element="P3 Shaft", crit=1.00),
        ],
        "rust": dict(center=(32, 15), r=(9, 4), strength=0.8),
        "spall": dict(center=(63, 8), r=(7, 4)),
        "archive": [("P2 Shaft", 61, 0.95), ("Bearing shelf B2", 47, 0.90), ("Abutment A1", 29, 0.70)],
    },
    "NGD": {
        "name": "Northgate Dam — Spillway S2",
        "kind": "Gravity dam · board-formed spillway wall",
        "owner": "Regional Water Authority", "seed_off": 101, "prefix": "D",
        "texture": "dam", "env": [
            dict(bright=0.94, gamma=1.05, blur=0.3, noise=2.5, theta=0.0, tx=0.0, ty=0.0, scale=1.000),
            dict(bright=1.18, gamma=0.85, blur=0.4, noise=3.5, theta=-1.8, tx=-3.0, ty=1.5, scale=1.004),
            dict(bright=0.80, gamma=1.15, blur=0.5, noise=3.0, theta=1.1, tx=2.5, ty=-2.0, scale=0.996),
            dict(bright=1.05, gamma=0.95, blur=0.6, noise=2.5, theta=-2.4, tx=-1.5, ty=-1.0, scale=1.008),
        ],
        "cracks": [
            dict(pts=[(10, 32), (28, 31), (48, 33), (70, 31), (86, 32)], widths=[0.40, 0.48, 0.55, 0.62],
                 grow=[0, 1.2, 2.6, 4.0], appear=0, branch=True, element="Spillway chute", crit=1.00),
            dict(pts=[(24, 50), (30, 44), (27, 38)], widths=[0.20, 0.22, 0.25, 0.28],
                 grow=[0, 0.5, 1.0, 1.5], appear=0, branch=False, element="Training wall", crit=0.85),
            dict(pts=[(66, 10), (68, 20), (66, 28)], widths=[0.13, 0.13, 0.14, 0.14],
                 grow=[0, 0.2, 0.4, 0.6], appear=0, branch=False, element="Spillway chute", crit=1.00),
            dict(pts=[(44, 52), (52, 55), (60, 57)], widths=[None, 0.16, 0.19, 0.23],
                 grow=[0, 0, 0.6, 1.2], appear=1, branch=False, element="Stilling basin", crit=0.90),
        ],
        "rust": dict(center=(50, 36), r=(11, 4), strength=1.0),
        "spall": dict(center=(18, 20), r=(6, 5)),
        "archive": [("Training wall W", 52, 0.85), ("Stilling basin", 44, 0.90), ("Crest gate pier", 33, 0.95)],
    },
    "A19": {
        "name": "A19 Overpass — Abutment A1",
        "kind": "Highway overpass · reinforced abutment wall",
        "owner": "National Highways (demo)", "seed_off": 202, "prefix": "B",
        "texture": "abutment", "env": [
            dict(bright=1.05, gamma=0.95, blur=0.3, noise=2.0, theta=0.0, tx=0.0, ty=0.0, scale=1.000),
            dict(bright=0.88, gamma=1.12, blur=0.5, noise=3.0, theta=2.0, tx=2.0, ty=2.0, scale=0.997),
            dict(bright=1.15, gamma=0.88, blur=0.8, noise=4.0, theta=-1.5, tx=-2.5, ty=-1.0, scale=1.005),
            dict(bright=0.98, gamma=1.02, blur=0.4, noise=2.5, theta=1.8, tx=1.5, ty=-2.0, scale=1.003),
        ],
        "cracks": [
            dict(pts=[(20, 16), (34, 26), (48, 36), (62, 46)], widths=[0.25, 0.30, 0.38, 0.46],
                 grow=[0, 1.0, 2.2, 3.6], appear=0, branch=True, element="Abutment wall", crit=0.95),
            dict(pts=[(70, 14), (72, 28), (70, 42)], widths=[0.15, 0.16, 0.17, 0.18],
                 grow=[0, 0.3, 0.6, 0.9], appear=0, branch=False, element="Wing wall E", crit=0.75),
            dict(pts=[(12, 44), (24, 46), (36, 45)], widths=[0.19, 0.21, 0.23, 0.26],
                 grow=[0, 0.4, 0.9, 1.4], appear=0, branch=False, element="Bearing shelf", crit=0.90),
            dict(pts=[(52, 10), (58, 14), (64, 12)], widths=[None, None, 0.15, 0.19],
                 grow=[0, 0, 0, 0.8], appear=2, branch=False, element="Abutment wall", crit=0.95),
        ],
        "rust": dict(center=(40, 30), r=(8, 5), strength=0.7),
        "spall": dict(center=(78, 50), r=(6, 4)),
        "archive": [("Wing wall W", 41, 0.75), ("Bearing shelf", 46, 0.90), ("Deck soffit span 2", 35, 0.85)],
    },
}

# -------------------------------------------------------------------- CSS ---
CSS = """
<style>
:root{--bg:#0B1220;--surf:#111A2E;--surf2:#16223A;--line:#22304F;--ink:#EDE9E0;
--mute:#8B93A7;--amber:#FFB020;--cyan:#2DD4FF;--mag:#FF5CF0;--green:#7CE38B;
--rust:#E8703A;--violet:#9D7BFF;--red:#FF4D4D;}
html,body,.stApp{background:var(--bg)!important;color:var(--ink)!important;
font-family:'Segoe UI',system-ui,-apple-system,sans-serif;}
.stApp{background:
 radial-gradient(1100px 520px at 8% -6%, rgba(255,176,32,.10), transparent 60%),
 radial-gradient(900px 600px at 100% 110%, rgba(45,212,255,.09), transparent 60%),
 radial-gradient(700px 400px at 60% 40%, rgba(255,92,240,.045), transparent 65%),
 linear-gradient(180deg,#0B1220 0%,#0C1526 55%,#0B1220 100%)!important;
 background-attachment:fixed!important;}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
 background-image:linear-gradient(rgba(45,212,255,.035) 1px,transparent 1px),
 linear-gradient(90deg,rgba(45,212,255,.035) 1px,transparent 1px);
 background-size:44px 44px;mask-image:radial-gradient(ellipse at 50% 20%,black 30%,transparent 80%);}
.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.05;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");}
[data-testid="stHeader"]{background:transparent!important;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0E1626,#0B1220)!important;
 border-right:1px solid var(--line)!important;}
.main .block-container{padding-top:.6rem;padding-bottom:3rem;max-width:1440px;position:relative;z-index:1;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0B1220;border-left:1px solid #16223A;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#FFB020,#E8703A);border-radius:6px;border:2px solid #0B1220;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#FFC95C,#FF8A50);}
*{scrollbar-width:thin;scrollbar-color:#E8703A #0B1220;}
.ct-top{position:sticky;top:0;z-index:70;display:flex;align-items:center;gap:14px;flex-wrap:wrap;
 padding:10px 16px;margin:0 0 14px;border:1px solid var(--line);border-radius:14px;
 background:linear-gradient(120deg,rgba(17,26,46,.92),rgba(22,34,58,.88));
 backdrop-filter:blur(12px);box-shadow:0 10px 34px rgba(0,0,0,.45);}
.ct-logo{display:flex;align-items:center;gap:10px;}
.ct-title{font-size:1.28rem;font-weight:800;letter-spacing:.4px;
 background:linear-gradient(90deg,#FFB020,#FF8A50 45%,#2DD4FF);-webkit-background-clip:text;background-clip:text;color:transparent;}
.ct-sub{font-size:.72rem;color:var(--mute);letter-spacing:1.6px;text-transform:uppercase;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;
 font-size:.72rem;font-weight:600;border:1px solid var(--line);background:#0E1626;color:var(--mute);white-space:nowrap;}
.chip.amber{color:#FFCF70;border-color:rgba(255,176,32,.45);background:rgba(255,176,32,.10);}
.chip.cyan{color:#9FE8FF;border-color:rgba(45,212,255,.45);background:rgba(45,212,255,.10);}
.chip.green{color:#B8F3C2;border-color:rgba(124,227,139,.45);background:rgba(124,227,139,.10);}
.chip.red{color:#FFB3B3;border-color:rgba(255,77,77,.5);background:rgba(255,77,77,.12);}
.chip.mag{color:#FFC4F6;border-color:rgba(255,92,240,.45);background:rgba(255,92,240,.10);}
.chip.violet{color:#D6C6FF;border-color:rgba(157,123,255,.45);background:rgba(157,123,255,.10);}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.dot.live{background:#7CE38B;box-shadow:0 0 0 0 rgba(124,227,139,.7);animation:pulse 1.4s infinite;}
.dot.idle{background:#8B93A7;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(124,227,139,.6)}70%{box-shadow:0 0 0 9px rgba(124,227,139,0)}100%{box-shadow:0 0 0 0 rgba(124,227,139,0)}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
.rise{animation:rise .55s cubic-bezier(.2,.7,.2,1) both;}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:6px 0 14px;}
.kpi{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:14px;padding:14px 16px;
 background:linear-gradient(150deg,#121C31,#0E1626);transition:transform .18s,border-color .18s,box-shadow .18s;}
.kpi:hover{transform:translateY(-3px);border-color:rgba(255,176,32,.5);box-shadow:0 12px 30px rgba(0,0,0,.4);}
.kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--acc,#FFB020);}
.kpi .k-label{font-size:.68rem;letter-spacing:1.4px;text-transform:uppercase;color:var(--mute);}
.kpi .k-val{font-size:1.7rem;font-weight:800;font-family:'Cascadia Code',Consolas,monospace;color:var(--ink);line-height:1.15;}
.kpi .k-sub{font-size:.72rem;color:var(--mute);}
.kpi .k-delta{font-size:.72rem;font-weight:700;color:var(--acc,#FFB020);}
.sec{display:flex;align-items:center;gap:10px;margin:18px 0 10px;}
.sec .bar{width:26px;height:3px;border-radius:2px;background:linear-gradient(90deg,#FFB020,#E8703A);}
.sec h3{margin:0;font-size:1.02rem;font-weight:700;color:var(--ink);letter-spacing:.3px;}
.sec .hint{font-size:.74rem;color:var(--mute);}
.stage-strip{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0;}
.stage{flex:1 1 120px;border:1px solid var(--line);border-radius:12px;padding:9px 11px;background:#0E1626;
 transition:border-color .2s,transform .2s;}
.stage.on{border-color:rgba(45,212,255,.65);background:linear-gradient(160deg,rgba(45,212,255,.12),#0E1626);transform:translateY(-2px);}
.stage.done{border-color:rgba(124,227,139,.4);}
.stage .s-name{font-size:.76rem;font-weight:700;color:var(--ink);}
.stage .s-io{font-size:.62rem;color:var(--mute);font-family:'Cascadia Code',Consolas,monospace;}
.arch{display:flex;align-items:stretch;gap:6px;flex-wrap:wrap;margin:8px 0 4px;}
.arch .node{flex:1 1 128px;border:1px solid var(--line);border-radius:12px;padding:10px;background:linear-gradient(160deg,#121C31,#0E1626);}
.arch .node b{font-size:.78rem;color:var(--ink);display:block;}
.arch .node span{font-size:.62rem;color:var(--mute);font-family:'Cascadia Code',Consolas,monospace;display:block;margin-top:3px;}
.arch .arr{align-self:center;color:#FFB020;font-size:1.1rem;}
.note{border:1px solid var(--line);border-left:4px solid var(--cyan);border-radius:10px;
 padding:10px 14px;background:rgba(45,212,255,.06);font-size:.8rem;color:#C9D4E8;margin:8px 0;}
.note.warn{border-left-color:var(--amber);background:rgba(255,176,32,.07);}
.note.danger{border-left-color:var(--red);background:rgba(255,77,77,.07);}
.rec{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:#0E1626;margin-bottom:10px;}
.rec b{color:var(--ink);}
.rec .meta{font-size:.72rem;color:var(--mute);}
button[kind="primary"],[data-testid="stBaseButton-primary"]{
 background:linear-gradient(120deg,#FFB020,#E8703A)!important;color:#1A1200!important;
 border:0!important;font-weight:700!important;border-radius:10px!important;
 box-shadow:0 4px 18px rgba(255,176,32,.25)!important;transition:transform .15s,box-shadow .15s!important;}
button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{transform:translateY(-2px);box-shadow:0 8px 26px rgba(255,176,32,.45)!important;}
button[kind="secondary"],[data-testid="stBaseButton-secondary"],[data-testid="stDownloadButton"] button{
 background:#121C31!important;color:#EDE9E0!important;border:1px solid #2A3B60!important;border-radius:10px!important;transition:border-color .15s,transform .15s!important;}
button[kind="secondary"]:hover,[data-testid="stBaseButton-secondary"]:hover,[data-testid="stDownloadButton"] button:hover{border-color:#2DD4FF!important;transform:translateY(-1px);}
[data-testid="stDownloadButton"] button,
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-secondary"],
button[kind="primary"],button[kind="secondary"]{width:100%;}
button:focus-visible{outline:2px solid #FFB020!important;outline-offset:2px!important;}
[data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line);flex-wrap:wrap;}
button[data-baseweb="tab"]{color:var(--mute)!important;font-weight:600!important;background:transparent!important;border-radius:10px 10px 0 0!important;}
button[data-baseweb="tab"][aria-selected="true"]{color:#FFCF70!important;background:linear-gradient(180deg,rgba(255,176,32,.10),transparent)!important;}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#FFB020,#E8703A)!important;height:3px!important;}
[data-baseweb="tab-border"]{background:var(--line)!important;}
[data-testid="stMetric"]{background:#0E1626;border:1px solid var(--line);border-radius:12px;padding:10px 12px;}
[data-testid="stMetricLabel"]{color:var(--mute)!important;text-transform:uppercase;letter-spacing:1px;font-size:.66rem!important;}
[data-testid="stMetricValue"]{color:var(--ink)!important;font-family:'Cascadia Code',Consolas,monospace!important;font-size:1.25rem!important;}
[data-testid="stImage"] img{width:100%;height:auto;border-radius:12px;border:1px solid var(--line);}
[data-testid="stExpander"]{border:1px solid var(--line)!important;border-radius:12px!important;background:#0E1626!important;}
[data-testid="stExpander"] summary:hover{color:#FFCF70!important;}
[data-testid="stDataFrame"]{width:100%;border:1px solid var(--line);border-radius:12px;}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,#FFB020,#E8703A,#2DD4FF)!important;}
div[data-baseweb="slider"]>div>div{background:#22304F!important;}
div[data-baseweb="slider"]>div>div>div{background:linear-gradient(90deg,#FFB020,#E8703A)!important;}
div[data-baseweb="slider"] div[role="slider"]{background:#FFB020!important;border-color:#FFB020!important;box-shadow:0 0 10px rgba(255,176,32,.6)!important;}
[data-baseweb="select"]>div{background:#121C31!important;border-color:#2A3B60!important;color:#EDE9E0!important;}
[data-baseweb="popover"] ul{background:#121C31!important;border:1px solid #2A3B60!important;}
[data-baseweb="menu"] li:hover{background:#1B2A47!important;}
.stTextInput input,.stNumberInput input{background:#121C31!important;color:#EDE9E0!important;border-color:#2A3B60!important;}
[data-testid="stToggle"] label p{color:#C9D4E8!important;font-size:.82rem!important;}
[data-testid="stToggle"] input:checked+div{background:#FFB020!important;}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#FFCF70!important;font-size:.85rem!important;letter-spacing:1.6px;text-transform:uppercase;}
.stCaption,small{color:var(--mute)!important;}
[data-testid="stStatusWidget"]{background:#0E1626!important;border:1px solid var(--line)!important;border-radius:12px!important;}
code,.stCode,pre{background:#0E1626!important;border:1px solid var(--line)!important;border-radius:10px!important;color:#9FE8FF!important;}
hr{border-color:var(--line)!important;}
.player-frame{border:1px solid rgba(45,212,255,.35);border-radius:14px;padding:6px;background:#0A0F1B;
 box-shadow:0 0 0 1px rgba(45,212,255,.08),0 18px 44px rgba(0,0,0,.5);}
.footer{margin-top:26px;padding:14px 16px;border:1px solid var(--line);border-radius:12px;background:#0E1626;
 font-size:.72rem;color:var(--mute);display:flex;gap:14px;flex-wrap:wrap;align-items:center;}
.mono{font-family:'Cascadia Code',Consolas,monospace;}
@media (max-width:820px){
 [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;}
 [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;min-width:100%!important;}
 .ct-top{position:static;}
}
</style>
"""

st.set_page_config(page_title="CrackTrack · CV-09", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------- Streamlit width compat ---
def _wide(fn) -> dict:
    """Return the correct full-width kwarg across Streamlit versions."""
    try:
        p = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if "use_container_width" in p:
        return {"use_container_width": True}
    if "width" in p:
        return {"width": "stretch"}
    return {}


W_DF = _wide(st.dataframe)
W_BTN = _wide(st.button)
W_DL = _wide(st.download_button)
W_PLT = _wide(st.plotly_chart)


# ------------------------------------------------------------------ utils ---
def rng_for(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def font(size: int) -> ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        try:
            _FONT_CACHE[size] = ImageFont.load_default(size=size)
        except TypeError:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def blend(base: np.ndarray, color: tuple[int, int, int], mask: np.ndarray, alpha: float) -> np.ndarray:
    out = base.astype(np.float32)
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def draw_chip(d: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fg="#1A1200", bg=AMBER, size=13):
    f = font(size)
    tb = d.textbbox((0, 0), text, font=f)
    w, h = tb[2] - tb[0], tb[3] - tb[1]
    x, y = xy
    d.rounded_rectangle([x - 5, y - 3, x + w + 6, y + h + 5], radius=5, fill=hex_rgb(bg))
    d.text((x, y), text, font=f, fill=hex_rgb(fg) if fg.startswith("#") else fg)


def b64_png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def content_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def risk_band(score: float) -> tuple[str, str]:
    if score >= 85:
        return "CRITICAL", RED
    if score >= 65:
        return "HIGH", RUST
    if score >= 35:
        return "MODERATE", AMBER
    return "LOW", GREEN


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def apply_affine(M: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """Apply a 2x3 or 3x3 affine to a 2-vector, returning a 2-vector."""
    M = np.asarray(M, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64).reshape(2)
    return M[:2, :2] @ pt + M[:2, 2]


# ------------------------------------------------------------- persistence --
@st.cache_resource
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, site TEXT, crack_id TEXT, action TEXT, old_mm REAL, new_mm REAL, reviewer TEXT, note TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, event TEXT, detail TEXT)")
    if conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0:
        conn.executemany("INSERT INTO reviews(ts,site,crack_id,action,old_mm,new_mm,reviewer,note) VALUES(?,?,?,?,?,?,?,?)", [
            ("2025-04-28 10:14:02", "RVS", "C-02", "accept", 0.28, 0.28, "demo.engineer", "Width confirmed against scale bar"),
            ("2024-05-03 09:41:55", "RVS", "C-01", "correct", 0.34, 0.36, "demo.engineer", "Sub-pixel profile under-read at branch"),
        ])
        conn.execute("INSERT INTO audit(ts,event,detail) VALUES(?,?,?)",
                     ("2025-04-28 10:15:00", "review.accept", "C-02 @ RVS V3"))
        conn.commit()
    return conn


def log_event(event: str, detail: str):
    c = db()
    c.execute("INSERT INTO audit(ts,event,detail) VALUES(?,?,?)", (now_iso(), event, detail))
    c.execute("DELETE FROM audit WHERE id NOT IN (SELECT id FROM audit ORDER BY id DESC LIMIT 500)")
    c.commit()


def add_review(site: str, crack_id: str, action: str, old_mm: float, new_mm: float, note: str):
    c = db()
    c.execute("INSERT INTO reviews(ts,site,crack_id,action,old_mm,new_mm,reviewer,note) VALUES(?,?,?,?,?,?,?,?)",
              (now_iso(), site, crack_id, action, old_mm, new_mm, "console.user", note))
    c.commit()
    log_event(f"review.{action}", f"{crack_id} @ {site} · {old_mm:.2f}→{new_mm:.2f} mm")


# ------------------------------------------------------------ data render ---
def mm2px(p, ss=1):
    return (p[0] / GSD0 * ss, p[1] / GSD0 * ss)


def build_base(site_key: str, seed: int) -> dict:
    cfg = SITES[site_key]
    rng = rng_for(seed + cfg["seed_off"])
    ss = 3
    Ws, Hs = W * ss, H * ss
    base = np.full((Hs, Ws), 165.0, np.float32)
    base += cv2.GaussianBlur(rng.normal(0, 7, (Hs, Ws)).astype(np.float32), (0, 0), 2.0 * ss)
    low = rng.normal(0, 1, (Hs // 48, Ws // 48)).astype(np.float32)
    base += cv2.resize(low, (Ws, Hs), interpolation=cv2.INTER_CUBIC) * 9.0
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(900):
        x, y = rng.integers(0, Ws), rng.integers(0, Hs)
        r = rng.integers(1, 3) * ss
        v = int(rng.integers(105, 140))
        d.ellipse([x - r, y - r, x + r, y + r], fill=v)
    if cfg["texture"] == "dam":
        for yy in range(0, Hs, 9 * ss):
            d.line([(0, yy), (Ws, yy)], fill=148, width=ss)
    elif cfg["texture"] == "abutment":
        for xx in range(0, Ws, 24 * ss):
            d.line([(xx, 0), (xx, Hs)], fill=152, width=ss)
    for tie in [(24, 32), (72, 32)]:
        x, y = mm2px(tie, ss)
        r = 2.2 / GSD0 * ss
        d.ellipse([x - r, y - r, x + r, y + r], fill=120)
        d.ellipse([x - r * .55, y - r * .55, x + r * .55, y + r * .55], fill=95)
    sp = cfg["spall"]; cx, cy = mm2px(sp["center"], ss)
    rx, ry = sp["r"][0] / GSD0 * ss, sp["r"][1] / GSD0 * ss
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=138)
    for _ in range(260):
        a = rng.uniform(0, 2 * math.pi); rr = math.sqrt(rng.uniform(0, 1))
        x, y = cx + rx * rr * math.cos(a), cy + ry * rr * math.sin(a)
        d.point((x, y), fill=int(rng.integers(90, 200)))
    for tx, ty in [(6, 6), (90, 6), (90, 58), (6, 58)]:
        x, y = mm2px((tx, ty), ss)
        s = 1.5 / GSD0 * ss
        d.rectangle([x - s, y - s, x + s, y + s], fill=28)
        d.rectangle([x - s * .45, y - s * .45, x + s * .45, y + s * .45], fill=235)
    return {"base_ss": np.asarray(img), "ss": ss}


def crack_polyline(spec: dict, v: int) -> list[tuple[float, float]]:
    pts = [tuple(p) for p in spec["pts"]]
    g = spec["grow"][v]
    if g > 0:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        dx, dy = x1 - x0, y1 - y0
        n = math.hypot(dx, dy) or 1
        pts[-1] = (x1 + dx / n * g, y1 + dy / n * g)
    return pts


def render_visit(site_key: str, seed: int, v: int, env_override: dict | None = None,
                 gsd_target: float | None = None) -> dict:
    cfg = SITES[site_key]
    base = build_base(site_key, seed)
    ss = base["ss"]; Ws, Hs = W * ss, H * ss
    rng = rng_for(seed + cfg["seed_off"] + 7 * v + 13)
    img = Image.fromarray(base["base_ss"].copy())
    d = ImageDraw.Draw(img)
    gt = Image.new("L", (Ws, Hs), 0)
    dg = ImageDraw.Draw(gt)
    for spec in cfg["cracks"]:
        if v < spec["appear"] or spec["widths"][v] is None:
            continue
        pts = [mm2px(p, ss) for p in crack_polyline(spec, v)]
        wpx = spec["widths"][v] / GSD0 * ss
        core = int(52 + rng.integers(0, 10))
        wd = max(1, int(round(wpx)))
        d.line(pts, fill=core, width=wd, joint="curve")
        dg.line(pts, fill=255, width=wd, joint="curve")
        if spec["branch"]:
            bi = 1
            bx, by = pts[bi]
            ang = math.atan2(pts[bi + 1][1] - by, pts[bi + 1][0] - bx) + 1.15
            bl = 7.0 / GSD0 * ss
            bp = [(bx, by), (bx + math.cos(ang) * bl * .5, by + math.sin(ang) * bl * .5),
                  (bx + math.cos(ang + .25) * bl, by + math.sin(ang + .25) * bl)]
            d.line(bp, fill=core + 15, width=max(1, int(round(wpx * .55))), joint="curve")
            dg.line(bp, fill=255, width=max(1, int(round(wpx * .55))), joint="curve")
    gray = np.asarray(img.resize((W, H), Image.LANCZOS))
    gt_small = np.asarray(gt.resize((W, H), Image.LANCZOS)) > 90
    rgb = np.stack([gray] * 3, axis=-1).astype(np.float32)
    ru = cfg["rust"]; cx, cy = mm2px(ru["center"]); rx, ry = ru["r"][0] / GSD0, ru["r"][1] / GSD0
    yy, xx = np.mgrid[0:H, 0:W]
    rmask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) < 1.0
    rmask &= (rng.random((H, W)) > 0.35)
    grow = 1.0 + 0.14 * v
    rmask = cv2.dilate(rmask.astype(np.uint8), np.ones((int(3 * grow), int(3 * grow)), np.uint8)).astype(bool)
    rust_col = np.array([150, 74, 34], np.float32) * ru["strength"]
    rgb[rmask] = 0.55 * rgb[rmask] + 0.45 * rust_col
    env = dict(cfg["env"][v])
    if env_override:
        env.update(env_override)
    rgb = rgb * env["bright"]
    rgb = 255.0 * np.power(rgb.clip(1, 255) / 255.0, env["gamma"])
    if env.get("shadow"):
        rgb *= np.linspace(1.0, 0.62, W, dtype=np.float32)[None, :, None]
    rgb += rng.normal(0, env["noise"], rgb.shape).astype(np.float32)
    rgb = rgb.clip(0, 255).astype(np.uint8)
    if env["blur"] > 0:
        rgb = cv2.GaussianBlur(rgb, (0, 0), env["blur"])
    M = cv2.getRotationMatrix2D((W / 2, H / 2), env["theta"], env["scale"])
    M[0, 2] += env["tx"]; M[1, 2] += env["ty"]
    rgb = cv2.warpAffine(rgb, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    gt_w = cv2.warpAffine(gt_small.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
    if gsd_target and abs(gsd_target - GSD0) > 1e-6:
        nw = int(round(MM_W / gsd_target)); nh = int(round(MM_H / gsd_target))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        gt_w = cv2.resize(gt_w.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
    return {"rgb": rgb, "gt": gt_w, "env": env, "true_M": M}


# -------------------------------------------------------------- CV stages ---
def quality_gate(rgb: np.ndarray) -> dict:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    luma = float(g.mean())
    status = "PASS"
    if lap < 35 or luma < 60 or luma > 215:
        status = "REJECT"
    elif lap < 90:
        status = "MARGINAL"
    return {"lap": lap, "luma": luma, "status": status}


def detect_targets(rgb: np.ndarray) -> dict:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pts = []
    for thr in (95, 115, 135):
        _, bw = cv2.threshold(g, thr, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand = []
        h, w = g.shape
        area_lo, area_hi = (w / W) ** 2 * 200, (w / W) ** 2 * 1400
        for c in cnts:
            a = cv2.contourArea(c)
            if not (area_lo < a < area_hi):
                continue
            x, y, bw_, bh_ = cv2.boundingRect(c)
            asp = bw_ / max(bh_, 1)
            ext = a / max(bw_ * bh_, 1)
            if 0.7 < asp < 1.4 and ext > 0.6:
                m = cv2.moments(c)
                cand.append((m["m10"] / m["m00"], m["m01"] / m["m00"], a))
        if len(cand) >= 4:
            cand.sort(key=lambda t: -t[2])
            cand = cand[:4]
            cand.sort(key=lambda t: t[1])
            top = sorted(cand[:2], key=lambda t: t[0])
            bot = sorted(cand[2:], key=lambda t: t[0])
            pts = np.array([top[0][:2], top[1][:2], bot[1][:2], bot[0][:2]], np.float32)
            break
    if len(pts) != 4:
        return {"ok": False, "pts": None, "gsd": GSD0 * (W / g.shape[1])}
    gsd = TARGET_BASELINE_MM / float(np.linalg.norm(pts[1] - pts[0]))
    return {"ok": True, "pts": pts, "gsd": gsd}


def segment(rgb: np.ndarray, scale: float) -> dict:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale < 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    inv = (255 - g).astype(np.float32) / 255.0
    ves = sato(inv, sigmas=(1, 2, 3), black_ridges=False).astype(np.float32)
    p99 = np.percentile(ves, 99.5)
    ves_n = (ves / p99).clip(0, 1) if p99 > 1e-9 else ves * 0
    mask = ves_n > 0.16
    mask = binary_closing(mask, disk(1))
    mask = remove_small_objects(mask, min_size=max(20, int(45 * scale * scale)))
    lab = cc_label(mask, connectivity=2)
    keep = np.zeros_like(mask)
    for region in range(1, lab.max() + 1):
        m = lab == region
        ys, xs = np.nonzero(m)
        if len(xs) < 20:
            continue
        w_ = int(np.ptp(xs)) + 1
        h_ = int(np.ptp(ys)) + 1
        solidity = len(xs) / (w_ * h_)
        aspect = max(w_, h_) / max(min(w_, h_), 1)
        if solidity > 0.72 and aspect < 2.2:
            continue
        keep |= m
    lab = cc_label(keep, connectivity=2)
    if scale < 1.0:
        ves_full = cv2.resize(ves_n, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        keep_full = cv2.resize(keep.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        lab_full = cc_label(keep_full, connectivity=2)
    else:
        ves_full, keep_full, lab_full = ves_n, keep, lab
    return {"mask": keep_full, "ves": ves_full, "lab": lab_full}


def _nbrs(p, pts):
    y, x = p
    return [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dy or dx) and (y + dy, x + dx) in pts]


def skeleton_metrics(comp: np.ndarray, gray: np.ndarray, gsd_eff: float, blur: float) -> dict | None:
    sk = skeletonize(comp)
    pts = set(map(tuple, np.argwhere(sk)))
    if len(pts) < 12:
        return None
    deg = {p: len(_nbrs(p, pts)) for p in pts}
    junctions = {p for p, d in deg.items() if d >= 3}
    endpoints = [p for p, d in deg.items() if d == 1]
    for e in endpoints:
        if e not in pts:
            continue
        chain, cur, prev = [], e, None
        while True:
            ns = [q for q in _nbrs(cur, pts) if q != prev]
            if cur in junctions:
                break
            chain.append(cur)
            if len(chain) > 8 or len(ns) != 1:
                chain = []
                break
            prev, cur = cur, ns[0]
        if chain:
            for q in chain:
                pts.discard(q)
    if len(pts) < 10:
        return None

    def bfs(start):
        dist = {start: 0.0}; parent = {start: None}; queue = [start]
        far, fd = start, 0.0
        while queue:
            nq = []
            for p in queue:
                for q in _nbrs(p, pts):
                    if q not in dist:
                        dist[q] = dist[p] + math.hypot(q[0] - p[0], q[1] - p[1])
                        parent[q] = p
                        if dist[q] > fd:
                            far, fd = q, dist[q]
                        nq.append(q)
            queue = nq
        return far, fd, parent

    a, _, _ = bfs(next(iter(pts)))
    b, length_px, parent = bfs(a)
    path = []
    cur = b
    while cur is not None:
        path.append(cur); cur = parent[cur]
    path.reverse()
    gf = gray.astype(np.float32)
    widths, contrasts = [], []
    for i in range(2, len(path) - 2, 4):
        y0, x0 = path[i - 2]; y1, x1 = path[i + 2]
        tx, ty = x1 - x0, y1 - y0
        n = math.hypot(tx, ty) or 1
        nx, ny = -ty / n, tx / n
        cy, cx = path[i]
        s = np.arange(-5, 5.01, 0.25)
        prof = map_coordinates(gf, [cy + ny * s, cx + nx * s], order=1, mode="nearest")
        outer = np.concatenate([prof[:6], prof[-6:]])
        bg = float(np.percentile(outer, 70)); core = float(prof.min())
        if bg - core < 18:
            continue
        dip = np.clip((bg - prof) / (bg - core), 0, 1.2)
        widths.append(float(dip.sum() * 0.25))
        contrasts.append(bg - core)
    if not widths:
        return None
    w_px = float(np.median(widths))
    w_p90 = float(np.percentile(widths, 90))
    contrast = float(np.median(contrasts))
    conf = 0.35 + 0.62 * (1 - math.exp(-((w_px / 1.6) ** 1.6)))
    conf *= (0.75 + 0.25 * clamp(contrast / 60, 0, 1))
    conf *= (1 - 0.12 * clamp(blur, 0, 1.5))
    conf = float(clamp(conf, 0.30, 0.985))
    ys, xs = np.nonzero(comp)
    cy, cx = float(ys.mean()), float(xs.mean())
    (ya, xa), (yb, xb) = path[0], path[-1]
    angle = math.degrees(math.atan2(yb - ya, xb - xa)) % 180
    w_mm = w_px * gsd_eff
    sigma = math.sqrt((0.35 * gsd_eff) ** 2 + (0.06 * w_mm) ** 2) * (1 + 0.5 * blur)
    return {"skel": np.array(sorted(pts)), "path": np.array(path), "w_px": w_px, "w_p90_px": w_p90,
            "len_mm": length_px * gsd_eff, "conf": conf, "centroid": (cx, cy), "angle": angle,
            "sigma_mm": sigma, "contrast": contrast}


def measure_all(seg: dict, rgb: np.ndarray, gsd_eff: float, blur: float, min_len_mm: float) -> list[dict]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    comps = []
    lab = seg["lab"]
    for region in range(1, lab.max() + 1):
        comp = lab == region
        met = skeleton_metrics(comp, gray, gsd_eff, blur)
        if met is None:
            continue
        if met["len_mm"] < min_len_mm:
            continue
        met["mask"] = comp
        met["ves_mean"] = float(seg["ves"][comp].mean())
        comps.append(met)
    comps.sort(key=lambda c: -c["len_mm"])
    return comps


def detect_defects(rgb: np.ndarray) -> list[dict]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rust = ((hsv[..., 0] < 22) & (hsv[..., 1] > 60) & (hsv[..., 2] > 60)).astype(np.uint8)
    rust = cv2.morphologyEx(rust, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = []
    n, lab, stats, cent = cv2.connectedComponentsWithStats(rust)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 300:
            out.append({"kind": "Corrosion staining", "color": RUST, "mask": lab == i,
                        "centroid": tuple(cent[i]), "area_mm2": stats[i, cv2.CC_STAT_AREA] * GSD0 ** 2,
                        "conf": 0.82})
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    local_var = cv2.blur((g.astype(np.float32) - cv2.blur(g.astype(np.float32), (9, 9))) ** 2, (11, 11))
    spall = ((local_var > 160) & (g < 150)).astype(np.uint8)
    spall = cv2.morphologyEx(spall, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(spall)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 500:
            out.append({"kind": "Spalling / delamination", "color": VIOLET, "mask": lab == i,
                        "centroid": tuple(cent[i]), "area_mm2": stats[i, cv2.CC_STAT_AREA] * GSD0 ** 2,
                        "conf": 0.68})
    return out


def register_visits(pts_v: np.ndarray, pts_0: np.ndarray, gsd0: float) -> dict:
    M, _ = cv2.estimateAffinePartial2D(pts_v.astype(np.float32), pts_0.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    proj = (M[:, :2] @ pts_v.T).T + M[:, 2]
    rmse_px = float(np.sqrt(np.mean(np.sum((proj - pts_0) ** 2, axis=1))))
    return {"M": M, "rmse_mm": rmse_px * gsd0}


def match_comps(comps_a: list[dict], comps_b: list[dict], M_b2a: np.ndarray, gsd_a: float) -> tuple[list[tuple[int, int]], list[int]]:
    if not comps_a or not comps_b:
        return [], list(range(len(comps_b)))
    cb = np.array([c["centroid"] for c in comps_b])
    cb_reg = (M_b2a[:, :2] @ cb.T).T + M_b2a[:, 2]
    ca = np.array([c["centroid"] for c in comps_a])
    cost = np.zeros((len(comps_a), len(comps_b)))
    for i in range(len(comps_a)):
        for j in range(len(comps_b)):
            d_mm = float(np.linalg.norm(ca[i] - cb_reg[j])) * gsd_a
            da = abs(comps_a[i]["angle"] - comps_b[j]["angle"])
            da = min(da, 180 - da)
            cost[i, j] = d_mm + 0.35 * da
    rows, cols = linear_sum_assignment(cost)
    pairs, used_b = [], set()
    for i, j in zip(rows, cols):
        if cost[i, j] < 14.0:
            pairs.append((i, j)); used_b.add(j)
    new = [j for j in range(len(comps_b)) if j not in used_b]
    return pairs, new


# ------------------------------------------------------------ 3D / twin ICP --
def build_twin(site_key: str, seed: int) -> dict:
    rng = rng_for(seed + SITES[site_key]["seed_off"] + 999)
    R, HGT = 0.6, 4.0
    th = rng.uniform(-math.pi, math.pi, 1600)
    z = rng.uniform(0, HGT, 1600)
    shaft = np.stack([R * np.cos(th), R * np.sin(th), z], axis=1)
    cap = rng.uniform([-0.9, -0.9, HGT], [0.9, 0.9, HGT + 0.5], (420, 3))
    cloud = np.vstack([shaft, cap]) + rng.normal(0, 0.002, (2020, 3))
    src_idx = rng.choice(len(cloud), 700, replace=False)
    A = cloud[src_idx]
    ang = math.radians(2.5)
    Rz = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    t_true = np.array([0.035, -0.020, 0.015])
    B = A @ Rz.T + t_true + rng.normal(0, 0.0008, A.shape)
    cur = B.copy(); tree = cKDTree(A); hist = []
    R_est, t_est = np.eye(3), np.zeros(3)
    for _ in range(15):
        d, idx = tree.query(cur)
        hist.append(float(np.sqrt(np.mean(d ** 2))) * 1000)
        P, Q = cur, A[idx]
        pc, qc = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        Ri = Vt.T @ U.T
        if np.linalg.det(Ri) < 0:
            Vt[-1] *= -1; Ri = Vt.T @ U.T
        ti = qc - Ri @ pc
        cur = cur @ Ri.T + ti
        R_est = Ri @ R_est; t_est = Ri @ t_est + ti
    d, _ = tree.query(cur)
    hist.append(float(np.sqrt(np.mean(d ** 2))) * 1000)
    return {"cloud": cloud, "A": A, "B": B, "B_aligned": cur, "R": R_est, "t": t_est,
            "rmse_hist": hist, "rmse_before_mm": hist[0], "rmse_after_mm": hist[-1]}


def crack_to_3d(pts_mm: list[tuple[float, float]]) -> np.ndarray:
    R = 0.6
    out = []
    for x, y in pts_mm:
        theta = -math.pi / 2 + (x - MM_W / 2) / 1000.0 / R
        zz = 2.1 - y / 1000.0
        out.append([R * math.cos(theta), R * math.sin(theta), zz])
    return np.array(out)


# ------------------------------------------------------------- full bundle --
@st.cache_data(max_entries=4, show_spinner=False)
def run_pipeline(site_key: str, seed: int, scale: float) -> dict:
    t0 = time.perf_counter()
    cfg = SITES[site_key]
    times: dict[str, float] = {}
    visits = []
    ts = time.perf_counter()
    for v in range(4):
        visits.append(render_visit(site_key, seed, v))
    times["ingest+render"] = time.perf_counter() - ts
    ts = time.perf_counter()
    for vd in visits:
        vd["gate"] = quality_gate(vd["rgb"])
        vd["targets"] = detect_targets(vd["rgb"])
    times["quality+calib"] = time.perf_counter() - ts
    ts = time.perf_counter()
    for vd in visits:
        vd["seg"] = segment(vd["rgb"], scale)
    times["segment"] = time.perf_counter() - ts
    ts = time.perf_counter()
    gsd0 = visits[0]["targets"]["gsd"]
    for v, vd in enumerate(visits):
        vd["gsd_eff"] = vd["targets"]["gsd"]
        blur_pen = (0.3 if vd["gate"]["status"] == "MARGINAL" else 0.0) + vd["env"]["blur"] * 0.3 + (1.0 - scale) * 0.6
        vd["comps"] = measure_all(vd["seg"], vd["rgb"], vd["gsd_eff"], blur_pen, 4.0)
        vd["defects"] = detect_defects(vd["rgb"])
        if v == 0:
            vd["reg"] = {"M": np.array([[1, 0, 0], [0, 1, 0]], float), "rmse_mm": 0.0}
        elif vd["targets"]["ok"] and visits[0]["targets"]["ok"]:
            vd["reg"] = register_visits(vd["targets"]["pts"], visits[0]["targets"]["pts"], gsd0)
        else:
            vd["reg"] = {"M": np.array([[1, 0, 0], [0, 1, 0]], float), "rmse_mm": float("nan")}
    times["measure+register"] = time.perf_counter() - ts
    ts = time.perf_counter()
    tracks: dict[int, dict] = {}
    next_id = 0
    for j in range(len(visits[0]["comps"])):
        tracks[next_id] = {"comps": {0: j}, "first": 0}
        next_id += 1
    for v in range(1, 4):
        prev = visits[v - 1]
        M_v = np.vstack([visits[v]["reg"]["M"], [0, 0, 1]])
        M_prev = np.vstack([prev["reg"]["M"], [0, 0, 1]])
        M_cur2prev = (np.linalg.inv(M_prev) @ M_v)[:2]
        prev_comps = prev["comps"]
        pairs, new = match_comps(prev_comps, visits[v]["comps"], M_cur2prev, gsd0)
        prev_track_of = {}
        for tid, tr in tracks.items():
            if v - 1 in tr["comps"]:
                prev_track_of[tr["comps"][v - 1]] = tid
        for i, j in pairs:
            tid = prev_track_of.get(i)
            if tid is None:
                tid = next_id; next_id += 1
                tracks[tid] = {"comps": {v - 1: i}, "first": v - 1}
            tracks[tid]["comps"][v] = j
        for j in new:
            tracks[next_id] = {"comps": {v: j}, "first": v}
            next_id += 1
    ordered = sorted(tracks.items(), key=lambda kv: (kv[1]["first"], -visits[kv[1]["first"]]["comps"][kv[1]["comps"][kv[1]["first"]]]["len_mm"]))
    track_list = []
    for n, (tid, tr) in enumerate(ordered):
        cid = f"{cfg['prefix']}-{n + 1:02d}"
        spec = cfg["cracks"][min(n, len(cfg["cracks"]) - 1)]
        track_list.append({"cid": cid, "comps": tr["comps"], "first": tr["first"],
                           "element": spec["element"], "crit": spec["crit"], "truth": spec["widths"]})
    times["match"] = time.perf_counter() - ts
    ts = time.perf_counter()
    twin = build_twin(site_key, seed)
    times["twin_icp"] = time.perf_counter() - ts
    f1s, werrs = [], []
    for v, vd in enumerate(visits):
        gt = vd["gt"]; pred = vd["seg"]["mask"]
        gdil = binary_dilation(gt, disk(1)); pdil = binary_dilation(pred, disk(1))
        prec = float((pred & gdil).sum() / max(pred.sum(), 1))
        rec = float((gt & pdil).sum() / max(gt.sum(), 1))
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        vd["f1"] = f1; f1s.append(f1)
        errs = []
        for tr in track_list:
            if v not in tr["comps"]:
                continue
            comp = vd["comps"][tr["comps"][v]]
            best, bi = 0.0, None
            for gi, spec in enumerate(cfg["cracks"]):
                if v < spec["appear"] or spec["widths"][v] is None:
                    continue
                gm = render_gt_single(site_key, seed, v, gi)
                ov = float((comp["mask"] & gm).sum())
                if ov > best:
                    best, bi = ov, gi
            if bi is not None and best > 20:
                errs.append(abs(comp["w_px"] * vd["gsd_eff"] - cfg["cracks"][bi]["widths"][v]))
        vd["werr"] = float(np.mean(errs)) if errs else float("nan")
        if errs:
            werrs.extend(errs)
    h0 = np.histogram(visits[0]["seg"]["ves"], bins=12, range=(0, 1))[0].astype(float) + 1e-6
    h3 = np.histogram(visits[3]["seg"]["ves"], bins=12, range=(0, 1))[0].astype(float) + 1e-6
    p, q = h0 / h0.sum(), h3 / h3.sum()
    psi = float(np.sum((p - q) * np.log(p / q)))
    total = time.perf_counter() - t0
    core = {"site": site_key, "seed": seed, "scale": scale,
            "widths_px": {tr["cid"]: {v: visits[v]["comps"][j]["w_px"] for v, j in tr["comps"].items()} for tr in track_list},
            "gsd": [vd["gsd_eff"] for vd in visits]}
    return {"site": site_key, "seed": seed, "scale": scale, "visits": visits, "tracks": track_list,
            "twin": twin, "times": times, "total_s": total, "psi": psi,
            "f1_last": f1s[-1], "wmae": float(np.mean(werrs)) if werrs else float("nan"),
            "reg_mm": visits[3]["reg"]["rmse_mm"], "hash": content_hash(core)}


@st.cache_data(max_entries=32, show_spinner=False)
def render_gt_single(site_key: str, seed: int, v: int, gi: int) -> np.ndarray:
    cfg = SITES[site_key]; ss = 3
    spec = cfg["cracks"][gi]
    if v < spec["appear"] or spec["widths"][v] is None:
        return np.zeros((H, W), bool)
    gt = Image.new("L", (W * ss, H * ss), 0)
    dg = ImageDraw.Draw(gt)
    pts = [mm2px(p, ss) for p in crack_polyline(spec, v)]
    wd = max(1, int(round(spec["widths"][v] / GSD0 * ss)))
    dg.line(pts, fill=255, width=wd, joint="curve")
    g = np.asarray(gt.resize((W, H), Image.LANCZOS)) > 90
    env = cfg["env"][v]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), env["theta"], env["scale"])
    M[0, 2] += env["tx"]; M[1, 2] += env["ty"]
    return cv2.warpAffine(g.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)


# ------------------------------------------------- display-layer assembling --
def assemble_tracks(bundle: dict, gsd_override: float, asof: int) -> pd.DataFrame:
    rows = []
    for tr in bundle["tracks"]:
        widths, sigmas, confs, lens = {}, {}, {}, {}
        for v, j in tr["comps"].items():
            comp = bundle["visits"][v]["comps"][j]
            g = gsd_override if gsd_override > 0 else bundle["visits"][v]["gsd_eff"]
            widths[v] = comp["w_px"] * g
            sigmas[v] = math.sqrt((0.35 * g) ** 2 + (0.06 * comp["w_px"] * g) ** 2)
            confs[v] = comp["conf"]; lens[v] = comp["len_mm"]
        if asof not in widths:
            continue
        vs = sorted(v for v in widths if v <= asof)
        w_now = widths[asof]
        if len(vs) >= 2:
            span = VISITS[vs[-1]]["years"] - VISITS[vs[0]]["years"]
            rate = (widths[vs[-1]] - widths[vs[0]]) / max(span, 0.1)
        elif tr["first"] == asof and asof > 0:
            rate = 0.12
        else:
            rate = 0.0
        conf = confs[asof]
        sw = clamp(w_now / 0.5, 0, 1); sr = clamp(rate / 0.06, 0, 1)
        sl = clamp(lens[asof] / 60, 0, 1)
        score = 100 * tr["crit"] * (0.45 * sw + 0.35 * sr + 0.10 * sl + 0.10 * (1 - conf))
        band, col = risk_band(score)
        trend = "▲ accelerating" if rate > 0.04 else ("↗ growing" if rate > 0.01 else "● stable")
        w_prev = widths.get(asof - 1)
        rows.append({"Crack": tr["cid"], "Element": tr["element"],
                     "Width mm": round(w_now, 3), "±σ": round(sigmas[asof], 3),
                     "Prev mm": round(w_prev, 3) if w_prev else None,
                     "Δ mm": round(w_now - w_prev, 3) if w_prev else None,
                     "Rate mm/yr": round(rate, 3), "Length mm": round(lens[asof], 1),
                     "Conf": round(conf, 2), "Trend": trend,
                     "Risk": round(score, 1), "Band": band,
                     "Status": "NEW" if tr["first"] == asof and asof > 0 else "matched",
                     "_color": col, "_widths": widths, "_sigmas": sigmas, "_first": tr["first"],
                     "_rate": rate, "_conf": conf, "_crit": tr["crit"]})
    return pd.DataFrame(rows)


def element_ranking(df: pd.DataFrame, site_key: str) -> pd.DataFrame:
    rows = []
    for el, g in df.groupby("Element"):
        score = 0.7 * g["Risk"].max() + 0.3 * g["Risk"].mean()
        rows.append({"Element": el, "Score": round(score, 1), "Cracks": len(g),
                     "Max width mm": g["Width mm"].max(), "Source": "measured (this run)"})
    for el, sc, crit in SITES[site_key]["archive"]:
        if el not in set(df["Element"]):
            rows.append({"Element": el, "Score": sc, "Cracks": 1, "Max width mm": None,
                         "Source": "archive (seeded record)"})
    out = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    out.insert(0, "Priority", range(1, len(out) + 1))
    out["Band"] = out["Score"].map(lambda s: risk_band(s)[0])
    return out


# ---------------------------------------------------------------- overlays --
def compose_overlay(bundle: dict, v: int, toggles: dict, conf_min: float, min_len: float,
                    gsd_override: float, show_unc: bool) -> np.ndarray:
    vd = bundle["visits"][v]
    out = vd["rgb"].copy()
    g = gsd_override if gsd_override > 0 else vd["gsd_eff"]
    if toggles["heat"]:
        heat = (CMAP_MAGMA(vd["seg"]["ves"])[..., :3] * 255).astype(np.uint8)
        m = vd["seg"]["ves"] > 0.05
        out[m] = (0.62 * out[m] + 0.38 * heat[m]).astype(np.uint8)
    keep_ids = []
    for tr in bundle["tracks"]:
        if v not in tr["comps"]:
            continue
        comp = vd["comps"][tr["comps"][v]]
        if comp["conf"] < conf_min or comp["len_mm"] < min_len:
            continue
        keep_ids.append((tr["cid"], comp))
        if toggles["mask"]:
            out = blend(out, hex_rgb(CYAN), comp["mask"], 0.34)
        if toggles["skel"]:
            sk = np.zeros(out.shape[:2], bool)
            pts = comp["path"]
            sk[pts[:, 0], pts[:, 1]] = True
            sk = binary_dilation(sk, disk(1))
            out = blend(out, hex_rgb(MAGENTA), sk, 0.9)
    if toggles["defects"]:
        for dfk in vd["defects"]:
            edge = binary_dilation(dfk["mask"], disk(2)) & ~dfk["mask"]
            out = blend(out, hex_rgb(dfk["color"]), edge, 0.95)
            out = blend(out, hex_rgb(dfk["color"]), dfk["mask"], 0.14)
    img = Image.fromarray(out)
    d = ImageDraw.Draw(img)
    if toggles["targets"] and vd["targets"]["ok"]:
        for i, (x, y) in enumerate(vd["targets"]["pts"]):
            d.line([x - 9, y, x + 9, y], fill=hex_rgb(CYAN), width=1)
            d.line([x, y - 9, x, y + 9], fill=hex_rgb(CYAN), width=1)
            d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=hex_rgb(CYAN), width=1)
            d.text((x + 8, y - 14), f"T{i + 1}", font=font(10), fill=hex_rgb(CYAN))
    if toggles["labels"]:
        for cid, comp in keep_ids:
            cx, cy = comp["centroid"]
            wmm = comp["w_px"] * g
            sig = math.sqrt((0.35 * g) ** 2 + (0.06 * wmm) ** 2)
            txt = f"{cid}  {wmm:.2f}" + (f"±{sig:.2f}" if show_unc else "") + " mm"
            col = AMBER if wmm >= SERVICE_LIMIT_MM else GREEN
            draw_chip(d, (int(clamp(cx - 40, 4, W - 150)), int(clamp(cy - 26, 4, H - 22))), txt, bg=col, size=12)
        if toggles["defects"]:
            for dfk in vd["defects"]:
                cx, cy = dfk["centroid"]
                draw_chip(d, (int(clamp(cx - 30, 4, W - 170)), int(clamp(cy + 8, 4, H - 20))),
                          f"{dfk['kind'].split(' ')[0]} {dfk['area_mm2']:.0f} mm²", bg=dfk["color"], size=11)
    d.rectangle([0, 0, W - 1, 26], fill=(10, 15, 27))
    d.text((8, 6), f"{VISITS[v]['label']}  ·  GSD {g:.3f} mm/px  ·  gate {vd['gate']['status']}",
           font=font(12), fill=hex_rgb("#9FE8FF"))
    bar_px = int(10 / g)
    bx, by = W - bar_px - 18, H - 18
    d.line([bx, by, bx + bar_px, by], fill=hex_rgb(AMBER), width=3)
    d.line([bx, by - 5, bx, by + 5], fill=hex_rgb(AMBER), width=2)
    d.line([bx + bar_px, by - 5, bx + bar_px, by + 5], fill=hex_rgb(AMBER), width=2)
    d.text((bx, by - 18), "10 mm", font=font(11), fill=hex_rgb(AMBER))
    return np.asarray(img)


# ------------------------------------------------------------- eval harness --
EVAL_CONFIGS = [
    ("overcast", "Mavic-3E", 0.125, dict(bright=1.0, gamma=1.0, blur=0.3, noise=2)),
    ("overcast", "Phantom-4", 0.125, dict(bright=0.95, gamma=1.05, blur=0.6, noise=4)),
    ("overcast", "Handheld", 0.1875, dict(bright=0.9, gamma=1.1, blur=0.9, noise=6)),
    ("direct-sun", "Mavic-3E", 0.125, dict(bright=1.25, gamma=0.85, blur=0.3, noise=2, shadow=True)),
    ("direct-sun", "Phantom-4", 0.1875, dict(bright=1.2, gamma=0.9, blur=0.6, noise=4, shadow=True)),
    ("direct-sun", "Handheld", 0.25, dict(bright=1.15, gamma=0.9, blur=0.9, noise=6, shadow=True)),
    ("shadow", "Mavic-3E", 0.125, dict(bright=0.72, gamma=1.15, blur=0.3, noise=2)),
    ("shadow", "Phantom-4", 0.1875, dict(bright=0.7, gamma=1.2, blur=0.6, noise=4)),
    ("shadow", "Handheld", 0.25, dict(bright=0.68, gamma=1.2, blur=0.9, noise=6)),
    ("overcast", "Mavic-3E", 0.1875, dict(bright=1.0, gamma=1.0, blur=0.3, noise=2)),
    ("direct-sun", "Mavic-3E", 0.25, dict(bright=1.2, gamma=0.88, blur=0.4, noise=3, shadow=True)),
    ("shadow", "Mavic-3E", 0.25, dict(bright=0.7, gamma=1.18, blur=0.4, noise=3)),
]


@st.cache_data(max_entries=2, show_spinner=False)
def run_eval(site_key: str, seed: int) -> dict:
    cfg = SITES[site_key]
    rows, calib = [], []
    fp_count = miss_count = branch_bias = 0
    examples: dict[str, np.ndarray] = {}
    for light, dev, gsd, env in EVAL_CONFIGS:
        vd = render_visit(site_key, seed, 3, env_override=env, gsd_target=gsd)
        seg = segment(vd["rgb"], 1.0)
        tg = detect_targets(vd["rgb"])
        g = tg["gsd"] if tg["ok"] else gsd
        comps = measure_all(seg, vd["rgb"], g, env["blur"] * 0.3, 3.0)
        gt, pred = vd["gt"], seg["mask"]
        gdil, pdil = binary_dilation(gt, disk(1)), binary_dilation(pred, disk(1))
        prec = float((pred & gdil).sum() / max(pred.sum(), 1))
        rec = float((gt & pdil).sum() / max(gt.sum(), 1))
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        g0 = cv2.cvtColor(vd["rgb"], cv2.COLOR_RGB2GRAY)
        base_mask = cv2.adaptiveThreshold(g0, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 7) > 0
        base_mask = remove_small_objects(base_mask, min_size=40)
        bd = binary_dilation(base_mask, disk(1))
        bp = float((base_mask & gdil).sum() / max(base_mask.sum(), 1))
        br = float((gt & bd).sum() / max(gt.sum(), 1))
        bf1 = 2 * bp * br / max(bp + br, 1e-9)
        gts = []
        for gi in range(len(cfg["cracks"])):
            if cfg["cracks"][gi]["widths"][3] is None:
                continue
            gm = render_gt_single(site_key, seed, 3, gi)
            if vd["rgb"].shape[1] != W:
                gm = cv2.resize(gm.astype(np.uint8), (vd["rgb"].shape[1], vd["rgb"].shape[0]),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
            gts.append(gm)
        gt0r = gts[0] if gts else np.zeros_like(gt)
        best, bcomp = 0.0, None
        for c in comps:
            ov = float((c["mask"] & gt0r).sum())
            if ov > best:
                best, bcomp = ov, c
        truth = cfg["cracks"][0]["widths"][3]
        if bcomp is not None and best > 15:
            werr = abs(bcomp["w_px"] * g - truth)
            conf = bcomp["conf"]
            if bcomp["w_px"] * g > truth * 1.12:
                branch_bias += 1
        else:
            werr, conf = float("nan"), 0.35
            miss_count += 1
        for c in comps:
            if float((c["mask"] & gt).sum()) <= 15:
                fp_count += 1
        if miss_count == 1 and "miss" not in examples:
            examples["miss"] = vd["rgb"].copy()
        if fp_count >= 1 and "fp" not in examples:
            ex = vd["rgb"].copy()
            ex = blend(ex, hex_rgb(RED), seg["mask"] & ~binary_dilation(gt, disk(2)), 0.8)
            examples["fp"] = ex
        if branch_bias >= 1 and "branch" not in examples and bcomp is not None:
            ex = vd["rgb"].copy()
            ex = blend(ex, hex_rgb(VIOLET), bcomp["mask"], 0.5)
            examples["branch"] = ex
        calib.append((conf, 0 if math.isnan(werr) else int(werr <= 0.05)))
        for c in comps:
            hit = any(float((c["mask"] & gm).sum()) > 25 for gm in gts)
            calib.append((c["conf"], int(hit)))
        rows.append({"Lighting": light, "Device": dev, "GSD mm/px": gsd,
                     "F1 (full)": round(f1, 3), "F1 (threshold baseline)": round(bf1, 3),
                     "Width err mm": round(werr, 3) if not math.isnan(werr) else None,
                     "Conf": round(conf, 2)})
    rob = []
    for blur in (0.0, 0.6, 1.2, 1.8):
        vd = render_visit(site_key, seed, 3, env_override=dict(blur=blur, noise=2))
        seg = segment(vd["rgb"], 1.0)
        comps = measure_all(seg, vd["rgb"], GSD0, blur * 0.3, 3.0)
        gt0 = render_gt_single(site_key, seed, 3, 0)
        best, bc = 0.0, None
        for c in comps:
            ov = float((c["mask"] & gt0).sum())
            if ov > best:
                best, bc = ov, c
        err = abs(bc["w_px"] * GSD0 - cfg["cracks"][0]["widths"][3]) if bc else float("nan")
        rob.append(("Motion blur σ", blur, err))
    for noise in (0.0, 4.0, 8.0, 12.0):
        vd = render_visit(site_key, seed, 3, env_override=dict(blur=0.2, noise=noise))
        seg = segment(vd["rgb"], 1.0)
        comps = measure_all(seg, vd["rgb"], GSD0, 0, 3.0)
        gt0 = render_gt_single(site_key, seed, 3, 0)
        best, bc = 0.0, None
        for c in comps:
            ov = float((c["mask"] & gt0).sum())
            if ov > best:
                best, bc = ov, c
        err = abs(bc["w_px"] * GSD0 - cfg["cracks"][0]["widths"][3]) if bc else float("nan")
        rob.append(("Sensor noise σ", noise, err))
    cal = np.array(calib)
    bins = np.linspace(0.3, 1.0, 8)
    accs, confs_bin, counts = [], [], []
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (cal[:, 0] >= lo) & (cal[:, 0] < hi)
        if m.sum() == 0:
            accs.append(None); confs_bin.append((lo + hi) / 2); counts.append(0); continue
        acc = cal[m, 1].mean(); cf = cal[m, 0].mean()
        accs.append(float(acc)); confs_bin.append(float(cf)); counts.append(int(m.sum()))
        ece += m.sum() / len(cal) * abs(acc - cf)
    return {"rows": pd.DataFrame(rows), "robust": rob, "ece": float(ece),
            "bin_conf": confs_bin, "bin_acc": accs, "bin_n": counts,
            "failures": {"miss": miss_count, "fp": fp_count, "branch": branch_bias},
            "examples": examples}


# ---------------------------------------------------------- plotly helpers ---
def fig_base(height=340) -> go.Figure:
    f = go.Figure()
    f.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(14,22,38,.55)",
                    font=dict(color="#C9D4E8", family="Segoe UI", size=12),
                    margin=dict(l=46, r=18, t=30, b=40),
                    legend=dict(bgcolor="rgba(0,0,0,0)"),
                    xaxis=dict(gridcolor="#1E2A44", zerolinecolor="#22304F"),
                    yaxis=dict(gridcolor="#1E2A44", zerolinecolor="#22304F"))
    return f


def growth_fig(df: pd.DataFrame, selected: str | None, show_unc: bool) -> go.Figure:
    f = fig_base(360)
    for i, r in df.iterrows():
        vs = sorted(r["_widths"])
        xs = [VISITS[v]["date"] for v in vs]
        ys = [r["_widths"][v] for v in vs]
        col = CHART_HUES[i % len(CHART_HUES)]
        sel = r["Crack"] == selected
        if sel and show_unc:
            sig = [r["_sigmas"][v] for v in vs]
            f.add_trace(go.Scatter(x=xs + xs[::-1],
                                   y=[y + s for y, s in zip(ys, sig)] + [y - s for y, s in zip(ys, sig)][::-1],
                                   fill="toself", fillcolor="rgba(255,176,32,.14)",
                                   line=dict(width=0), hoverinfo="skip", showlegend=False))
        f.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=r["Crack"],
                               line=dict(color=col, width=3.5 if sel else 2, dash=DASHES[i % 4]),
                               marker=dict(size=8 if sel else 6, symbol="circle"),
                               hovertemplate=f"{r['Crack']} · %{{x}}<br>%{{y:.3f}} mm<extra></extra>"))
        f.add_annotation(x=xs[-1], y=ys[-1], text=f"<b>{r['Crack']}</b> {ys[-1]:.2f}",
                         showarrow=False, xanchor="left", xshift=8, font=dict(color=col, size=11))
    f.add_hline(y=SERVICE_LIMIT_MM, line=dict(color=RED, dash="dash", width=1.5),
                annotation_text="indicative serviceability 0.30 mm", annotation_font_color=RED,
                annotation_position="top left")
    f.update_layout(yaxis_title="Width (mm)", xaxis_title="Inspection date",
                    showlegend=False, margin=dict(r=90))
    return f


def twin_fig(bundle: dict, asof: int, df: pd.DataFrame, show_unreg: bool,
             elements: list[str], opacity: float, camera: dict | None, rev: str) -> go.Figure:
    tw = bundle["twin"]
    cl = tw["cloud"]
    f = go.Figure()
    f.add_trace(go.Scatter3d(x=cl[:, 0], y=cl[:, 1], z=cl[:, 2], mode="markers",
                             marker=dict(size=1.7, color=cl[:, 2], opacity=opacity,
                                         colorscale=[[0, "#22304F"], [0.5, "#4D7CFF"], [1, "#8FB8FF"]],
                                         showscale=False), hoverinfo="skip", name="Visit-1 cloud"))
    if show_unreg:
        B = tw["B"]
        f.add_trace(go.Scatter3d(x=B[:, 0], y=B[:, 1], z=B[:, 2], mode="markers",
                                 marker=dict(size=2.1, color=AMBER, opacity=0.85), name="Visit-4 (unregistered)"))
        Ba = tw["B_aligned"]
        f.add_trace(go.Scatter3d(x=Ba[:, 0], y=Ba[:, 1], z=Ba[:, 2], mode="markers",
                                 marker=dict(size=2.1, color=CYAN, opacity=0.85), name="Visit-4 (ICP aligned)"))
    risk_map = {r["Crack"]: (r["_color"], r["Width mm"], r["Risk"]) for _, r in df.iterrows()}
    cfg = SITES[bundle["site"]]
    for i, tr in enumerate(bundle["tracks"]):
        if asof not in tr["comps"] or tr["element"] not in elements:
            continue
        cid = tr["cid"]
        col, wmm, risk = risk_map.get(cid, (MUTE, 0, 0))
        gi = min(i, len(cfg["cracks"]) - 1)
        pts3 = crack_to_3d(crack_polyline(cfg["cracks"][gi], asof))
        f.add_trace(go.Scatter3d(x=pts3[:, 0], y=pts3[:, 1], z=pts3[:, 2], mode="lines+markers",
                                 line=dict(color=col, width=7), marker=dict(size=3, color=col), name=cid,
                                 hovertemplate=f"{cid} · {wmm:.2f} mm · risk {risk:.0f}<extra></extra>"))
    f.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#C9D4E8"),
                    margin=dict(l=0, r=0, t=10, b=0), showlegend=True,
                    legend=dict(bgcolor="rgba(14,22,38,.7)", x=0.01, y=0.99), uirevision=rev,
                    scene=dict(bgcolor="rgba(10,15,27,.6)",
                               xaxis=dict(gridcolor="#1E2A44", title="x (m)"),
                               yaxis=dict(gridcolor="#1E2A44", title="y (m)"),
                               zaxis=dict(gridcolor="#1E2A44", title="z (m)"),
                               aspectmode="data", camera=camera or dict(eye=dict(x=1.6, y=-1.6, z=0.7))))
    return f


def risk_bar_fig(rank: pd.DataFrame) -> go.Figure:
    cols = [risk_band(s)[1] for s in rank["Score"]]
    f = fig_base(300)
    f.add_trace(go.Bar(y=rank["Element"], x=rank["Score"], orientation="h",
                       marker=dict(color=cols, line=dict(color="#0B1220", width=1)),
                       text=[f"{s:.0f} · {b}" for s, b in zip(rank["Score"], rank["Band"])],
                       textposition="outside", textfont=dict(color="#EDE9E0"),
                       hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    f.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 108], title="Risk score"),
                    margin=dict(l=140, r=60))
    return f


def icp_fig(hist: list[float]) -> go.Figure:
    f = fig_base(220)
    f.add_trace(go.Scatter(y=hist, mode="lines+markers", line=dict(color=CYAN, width=2.5),
                           marker=dict(size=6, color=AMBER)))
    f.update_layout(xaxis_title="ICP iteration", yaxis_title="RMSE (mm)", showlegend=False)
    return f


def reliability_fig(ev: dict) -> go.Figure:
    f = fig_base(300)
    xs = ev["bin_conf"]
    ys = [a if a is not None else 0 for a in ev["bin_acc"]]
    f.add_trace(go.Bar(x=xs, y=ys, width=0.08, marker=dict(color=CYAN, opacity=0.85),
                       text=[f"n={n}" for n in ev["bin_n"]], textposition="outside",
                       textfont=dict(size=10, color=MUTE), name="Empirical accuracy"))
    f.add_trace(go.Scatter(x=[0.3, 1.0], y=[0.3, 1.0], mode="lines",
                           line=dict(color=AMBER, dash="dash"), name="Perfect calibration"))
    f.update_layout(xaxis=dict(title="Predicted confidence", range=[0.28, 1.02]),
                    yaxis=dict(title="Observed accuracy", range=[0, 1.1]), showlegend=False)
    f.add_annotation(x=0.62, y=0.12, text=f"ECE = {ev['ece']:.3f}", showarrow=False,
                     font=dict(color=AMBER, size=14))
    return f


def robust_fig(rob: list) -> go.Figure:
    f = fig_base(280)
    for name, col, dash in [("Motion blur σ", RUST, "solid"), ("Sensor noise σ", VIOLET, "dash")]:
        pts = [(x, e) for n, x, e in rob if n == name]
        f.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers",
                               name=name, line=dict(color=col, width=2.5, dash=dash), marker=dict(size=7)))
        f.add_annotation(x=pts[-1][0], y=pts[-1][1], text=name, showarrow=False,
                         xanchor="left", xshift=6, font=dict(color=col, size=11))
    f.update_layout(xaxis_title="Degradation level", yaxis_title="Width error (mm)",
                    showlegend=False, margin=dict(r=110))
    return f


def hist_drift_fig(bundle: dict) -> go.Figure:
    f = fig_base(240)
    for v, col, name in [(0, CYAN, "Visit-1"), (3, AMBER, "Visit-4")]:
        h = np.histogram(bundle["visits"][v]["seg"]["ves"], bins=24, range=(0, 1))[0]
        f.add_trace(go.Bar(x=np.linspace(0, 1, 24), y=h / h.sum(), name=name,
                           marker=dict(color=col, opacity=0.6)))
    f.update_layout(barmode="overlay", xaxis_title="Vesselness response", yaxis_title="Density",
                    legend=dict(orientation="h", y=1.1))
    return f


# ---------------------------------------------------------- sim frames ------
STAGES = [
    ("Drone ingest", "video→frames", "🛰️"),
    ("Quality gate", "frames→accepted", "🧪"),
    ("Photogrammetry", "frames→point cloud", "📐"),
    ("Crack segmenter", "image→mask+heat", "🧠"),
    ("Skeleton / width", "mask→mm ±σ", "📏"),
    ("Cross-visit matcher", "visits→tracks", "🔗"),
    ("Risk report", "tracks→priorities", "📋"),
]
NARR = [
    "Approach: drone sweeps the structural face at 0.125 mm/px ground sampling distance. Frames stream into the ingest gate.",
    "Quality gate rejects blurred / dark / occluded frames before any inference. Accepted frames feed SfM.",
    "Photogrammetry: tie-points triangulate a registered 3D point cloud of the structural element.",
    "Vesselness segmentation isolates hairline cracks; every prediction carries a confidence and a heat-map artefact.",
    "Skeletonisation + sub-pixel intensity profiles convert masks into calibrated metric widths with uncertainty.",
    "Coded survey targets register visits into one metric frame; cracks are matched across three years of inspections.",
    "Growth rates drive a transparent risk score per element. Report, CSV, JSON and twin exports are ready.",
]


def _hud_base(site_key: str, idx: int, n: int, stage: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (FW, FH), hex_rgb("#0A0F1B"))
    d = ImageDraw.Draw(img)
    for y in range(FH):
        t = y / FH
        d.line([(0, y), (FW, y)], fill=(int(10 + 8 * t), int(15 + 12 * t), int(27 + 20 * t)))
    d.rectangle([0, 0, FW, 32], fill=hex_rgb("#0E1626"))
    d.line([(0, 32), (FW, 32)], fill=hex_rgb(LINE))
    d.text((12, 8), "CRACKTRACK · LIVE INSPECTION", font=font(13), fill=hex_rgb(AMBER))
    d.text((250, 9), SITES[site_key]["name"], font=font(12), fill=hex_rgb("#9FE8FF"))
    d.text((FW - 190, 9), f"FRAME {idx + 1:03d}/{n:03d} · CPU", font=font(12), fill=hex_rgb(MUTE))
    d.ellipse([FW - 208, 12, FW - 200, 20], fill=hex_rgb(GREEN))
    d.rectangle([0, FH - 34, FW, FH], fill=hex_rgb("#0E1626"))
    d.line([(0, FH - 34), (FW, FH - 34)], fill=hex_rgb(LINE))
    x = 12
    for i, (nm, _, ic) in enumerate(STAGES):
        col = AMBER if i == stage else (GREEN if i < stage else MUTE)
        d.text((x, FH - 26), f"{ic} {nm}", font=font(11), fill=hex_rgb(col))
        x += 112
    d.rectangle([0, FH - 3, int(FW * (idx + 1) / n), FH], fill=hex_rgb(AMBER))
    return img, d


def _paste_pil(canvas: Image.Image, arr: np.ndarray, box: tuple[int, int, int, int]):
    im = Image.fromarray(arr).resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS)
    canvas.paste(im, (box[0], box[1]))
    ImageDraw.Draw(canvas).rectangle(box, outline=hex_rgb(LINE), width=1)


@st.cache_data(max_entries=3, show_spinner=False)
def build_frames(site_key: str, seed: int, scale: float, _bundle: dict) -> tuple[list, list]:
    bundle = _bundle
    cfg = SITES[site_key]
    frames, metas = [], []
    v3 = bundle["visits"][3]
    overlay_full = compose_overlay(bundle, 3, dict(mask=True, skel=False, heat=False, labels=True,
                                                   defects=True, targets=True), 0.0, 0.0, 0.0, True)
    mask_only = compose_overlay(bundle, 3, dict(mask=True, skel=False, heat=False, labels=False,
                                                defects=False, targets=False), 0.0, 0.0, 0.0, False)
    tw = bundle["twin"]
    proj = tw["cloud"][:, [0, 2]]
    pn = (proj - proj.min(0)) / (np.ptp(proj, axis=0) + 1e-9)
    nA, nB, nC, nD, nE, nF = 10, 8, 12, 10, 10, 16
    total = nA + nB + nC + nD + nE + nF
    idx = 0

    def add(img, stage, lat_key):
        nonlocal idx
        frames.append(np.asarray(img))
        metas.append({"stage": stage, "idx": idx,
                      "lat_ms": bundle["times"].get(lat_key, 0.05) * 1000 / 4,
                      "pts": int(len(tw["cloud"]) * clamp((idx - nA) / nB, 0, 1)) if stage <= 2 else len(tw["cloud"]),
                      "conf": float(np.mean([c["conf"] for c in v3["comps"]])) if v3["comps"] else 0.0})
        idx += 1

    for k in range(nA):
        img, d = _hud_base(site_key, idx, total, 0)
        px, py, pw, ph = 250, 70, 300, 300
        d.rounded_rectangle([px, py, px + pw, py + ph], radius=8, fill=(120, 124, 132))
        d.rectangle([px - 30, py - 18, px + pw + 30, py + 8], fill=(100, 104, 112))
        for yy in range(py + 20, py + ph, 26):
            d.line([(px, yy), (px + pw, yy)], fill=(110, 114, 122))
        d.rectangle([0, py + ph + 10, FW, FH - 34], fill=(12, 26, 44))
        for ti, tr in enumerate(bundle["tracks"]):
            gi = min(ti, len(cfg["cracks"]) - 1)
            pts = [(px + 20 + p[0] / MM_W * (pw - 40), py + 60 + p[1] / MM_H * (ph - 100))
                   for p in crack_polyline(cfg["cracks"][gi], 3)]
            d.line(pts, fill=hex_rgb(RED), width=2)
        t = k / (nA - 1)
        dx = int(80 + t * 560); dy = int(90 + 40 * math.sin(t * 6.28))
        d.line([(dx - 14, dy), (dx + 14, dy)], fill=hex_rgb(CYAN), width=2)
        d.line([(dx, dy - 8), (dx, dy + 8)], fill=hex_rgb(CYAN), width=2)
        for ox, oy in [(-14, 0), (14, 0), (0, -8), (0, 8)]:
            d.ellipse([dx + ox - 5, dy + oy - 5, dx + ox + 5, dy + oy + 5], outline=hex_rgb(CYAN))
        sweep_x = int(250 + t * 300)
        d.rectangle([sweep_x, py, sweep_x + 14, py + ph], fill=(45, 160, 200))
        for j in range(min(k, 5)):
            tx = 16 + j * 74
            _paste_pil(img, bundle["visits"][min(j, 3)]["rgb"], (tx, 330, tx + 66, 374))
            d = ImageDraw.Draw(img)
            d.text((tx + 2, 376), f"f{j + 1:02d} ✓", font=font(10), fill=hex_rgb(GREEN))
        d.text((16, 60), "GSD 0.125 mm/px", font=font(13), fill=hex_rgb(AMBER))
        d.text((16, 80), "ALT 6.2 m · WIND 3.1 m/s", font=font(12), fill=hex_rgb(MUTE))
        d.text((16, 100), f"SCAN {int(t * 100):3d}%", font=font(12), fill=hex_rgb(CYAN))
        add(img, 0, "ingest+render")
    for k in range(nB):
        img, d = _hud_base(site_key, idx, total, 1 if k < 4 else 2)
        _paste_pil(img, v3["rgb"], (16, 52, 356, 279))
        d = ImageDraw.Draw(img)
        gate = v3["gate"]
        draw_chip(d, (24, 288), f"LAP {gate['lap']:.0f} ✓", bg=GREEN, size=11)
        draw_chip(d, (130, 288), f"LUMA {gate['luma']:.0f} ✓", bg=GREEN, size=11)
        draw_chip(d, (240, 288), "TARGETS 4/4 ✓", bg=CYAN, size=11)
        if k >= 2:
            blur = cv2.GaussianBlur(v3["rgb"], (0, 0), 3.2)
            _paste_pil(img, blur, (16, 312, 106, 372))
            d = ImageDraw.Draw(img)
            draw_chip(d, (20, 316), "REJECT · blur", bg=RED, fg="#FFF", size=10)
        t = (k + 1) / nB
        npts = int(len(pn) * t)
        for j in range(npts):
            x = 420 + pn[j, 0] * 330; y = 340 - pn[j, 1] * 270
            d.point((x, y), fill=hex_rgb(CYAN))
            if j % 97 == 0:
                d.ellipse([x - 2, y - 2, x + 2, y + 2], outline=hex_rgb(AMBER))
        d.text((420, 52), f"SfM POINTS {npts:,}", font=font(13), fill=hex_rgb(AMBER))
        d.text((420, 72), "tie-point triangulation · bundle adj.", font=font(11), fill=hex_rgb(MUTE))
        add(img, 1 if k < 4 else 2, "quality+calib")
    for k in range(nC):
        img, d = _hud_base(site_key, idx, total, 3)
        t = (k + 1) / nC
        base = v3["rgb"].copy()
        reveal = int(W * t)
        mixed = base.copy(); mixed[:, :reveal] = mask_only[:, :reveal]
        _paste_pil(img, mixed, (16, 52, 496, 372))
        d = ImageDraw.Draw(img)
        d.line([(16 + 480 * t, 52), (16 + 480 * t, 372)], fill=hex_rgb(CYAN), width=2)
        d.text((516, 56), "SEGMENTER", font=font(13), fill=hex_rgb(AMBER))
        d.text((516, 76), "vesselness + morphology", font=font(11), fill=hex_rgb(MUTE))
        d.text((516, 92), "(trained U-Net/SegFormer", font=font(11), fill=hex_rgb(MUTE))
        d.text((516, 106), " plugs into same interface)", font=font(11), fill=hex_rgb(MUTE))
        for j, c in enumerate(v3["comps"][:4]):
            y = 140 + j * 46
            w = int(240 * c["conf"] * t)
            d.rectangle([516, y, 516 + 240, y + 14], outline=hex_rgb(LINE))
            d.rectangle([516, y, 516 + w, y + 14], fill=hex_rgb(CHART_HUES[j % 8]))
            d.text((516, y + 18), f"conf {c['conf']:.2f}", font=font(10), fill=hex_rgb(MUTE))
        d.text((516, 340), f"F1 vs GT  {v3['f1']:.3f}", font=font(14), fill=hex_rgb(GREEN))
        add(img, 3, "segment")
    main_comp = None; main_cid = ""
    for tr in bundle["tracks"]:
        if 3 in tr["comps"]:
            main_comp = v3["comps"][tr["comps"][3]]
            main_cid = tr["cid"]
            break
    for k in range(nD):
        img, d = _hud_base(site_key, idx, total, 4)
        t = (k + 1) / nD
        sk = v3["rgb"].copy()
        if main_comp is not None:
            path = main_comp["path"]
            nshow = max(2, int(len(path) * t))
            m = np.zeros(sk.shape[:2], bool)
            m[path[:nshow, 0], path[:nshow, 1]] = True
            sk = blend(sk, hex_rgb(MAGENTA), binary_dilation(m, disk(1)), 0.95)
        _paste_pil(img, sk, (16, 52, 496, 372))
        d = ImageDraw.Draw(img)
        if main_comp is not None and t > 0.35:
            cx, cy = main_comp["centroid"]
            sx = 16 + cx / W * 480; sy = 52 + cy / H * 320
            gap = 14 + 8 * math.sin(k)
            d.line([(sx - gap, sy - 22), (sx - gap, sy + 22)], fill=hex_rgb(AMBER), width=2)
            d.line([(sx + gap, sy - 22), (sx + gap, sy + 22)], fill=hex_rgb(AMBER), width=2)
            d.line([(sx - gap, sy), (sx + gap, sy)], fill=hex_rgb(AMBER), width=1)
            g = v3["gsd_eff"]; wmm = main_comp["w_px"] * g
            sig = math.sqrt((0.35 * g) ** 2 + (0.06 * wmm) ** 2)
            draw_chip(d, (int(sx - 60), int(sy - 46)), f"{main_cid}  {wmm:.2f} ± {sig:.2f} mm", bg=AMBER, size=13)
        d.text((516, 56), "METRIC WIDTHS", font=font(13), fill=hex_rgb(AMBER))
        for j, c in enumerate(v3["comps"][:4]):
            if t * 4 > j:
                g = v3["gsd_eff"]
                d.text((516, 90 + j * 40), f"● {c['w_px'] * g:.3f} mm", font=font(15), fill=hex_rgb(CHART_HUES[j % 8]))
                d.text((516, 110 + j * 40), f"   L {c['len_mm']:.1f} mm · sub-pixel profile", font=font(10), fill=hex_rgb(MUTE))
        d.text((516, 300), "σ from GSD + contrast", font=font(11), fill=hex_rgb(CYAN))
        d.text((516, 316), "σ_w = √((0.35·GSD)² + (0.06·w)²)", font=font(11), fill=hex_rgb(MUTE))
        add(img, 4, "measure+register")
    A2 = tw["A"][:, [0, 2]]; B2 = tw["B"][:, [0, 2]]; Ba2 = tw["B_aligned"][:, [0, 2]]
    allp = np.vstack([A2, B2])
    lo = allp.min(0); hi = np.ptp(allp, axis=0) + 1e-9

    def pp(P):
        return np.stack([420 + (P[:, 0] - lo[0]) / hi[0] * 330, 350 - (P[:, 1] - lo[1]) / hi[1] * 280], 1)

    for k in range(nE):
        img, d = _hud_base(site_key, idx, total, 5)
        t = (k + 1) / nE
        ease = 1 - (1 - t) ** 3
        Bt = B2 + (Ba2 - B2) * ease
        for P, col in [(pp(A2), CYAN), (pp(Bt), AMBER)]:
            for x, y in P[::2]:
                d.point((x, y), fill=hex_rgb(col))
        _paste_pil(img, v3["rgb"], (16, 52, 356, 279))
        d = ImageDraw.Draw(img)
        if v3["targets"]["ok"]:
            for x, y in v3["targets"]["pts"]:
                sx = 16 + x / W * 340; sy = 52 + y / H * 227
                r = 10 - int(4 * ease)
                d.ellipse([sx - r, sy - r, sx + r, sy + r], outline=hex_rgb(GREEN if t > 0.7 else CYAN), width=2)
        rmse = tw["rmse_before_mm"] + (tw["rmse_after_mm"] - tw["rmse_before_mm"]) * ease
        d.text((16, 292), f"ICP RESIDUAL  {rmse:5.2f} mm", font=font(16), fill=hex_rgb(GREEN if t > 0.8 else AMBER))
        d.text((16, 318), f"image-plane target residual {bundle['reg_mm']:.3f} mm", font=font(11), fill=hex_rgb(MUTE))
        d.text((16, 336), "coded targets · 84.0 mm baseline · scale lock", font=font(11), fill=hex_rgb(MUTE))
        d.text((420, 52), "VISIT-1", font=font(12), fill=hex_rgb(CYAN))
        d.text((490, 52), "VISIT-4", font=font(12), fill=hex_rgb(AMBER))
        add(img, 5, "twin_icp")
    df_all = assemble_tracks(bundle, 0.0, 3)
    rank = element_ranking(df_all, site_key)
    for k in range(nF):
        img, d = _hud_base(site_key, idx, total, 6)
        t = clamp((k + 1) / (nF - 4), 0, 1)
        gx, gy, gw, gh = 30, 80, 360, 240
        d.rectangle([gx, gy, gx + gw, gy + gh], outline=hex_rgb(LINE))
        d.text((gx, gy - 24), "WIDTH vs TIME (mm)", font=font(13), fill=hex_rgb(AMBER))
        for i in range(5):
            yy = gy + gh - i * gh / 4
            d.line([(gx, yy), (gx + gw, yy)], fill=hex_rgb("#16223A"))
            d.text((gx - 24, yy - 6), f"{i * 0.2:.1f}", font=font(10), fill=hex_rgb(MUTE))
        yl = gy + gh - SERVICE_LIMIT_MM / 0.8 * gh
        d.line([(gx, yl), (gx + gw, yl)], fill=hex_rgb(RED), width=1)
        for i, r in df_all.iterrows():
            vs = sorted(r["_widths"])
            pts = []
            for v in vs:
                x = gx + (VISITS[v]["years"] / 3.0) * gw * t
                y = gy + gh - clamp(r["_widths"][v] / 0.8, 0, 1) * gh
                pts.append((x, y))
            if len(pts) > 1:
                d.line(pts, fill=hex_rgb(CHART_HUES[i % 8]), width=2)
            for p in pts:
                d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=hex_rgb(CHART_HUES[i % 8]))
            if pts and t > 0.9:
                d.text((pts[-1][0] + 5, pts[-1][1] - 6), r["Crack"], font=font(10), fill=hex_rgb(CHART_HUES[i % 8]))
        if t > 0.85 and len(df_all):
            r0 = df_all.iloc[0]
            vs = sorted(r0["_widths"])
            w0 = r0["_widths"][vs[0]]; w1 = r0["_widths"][vs[-1]]
            draw_chip(d, (gx + 40, gy + 30), f"{w0:.2f} → {w1:.2f} mm · {r0['Rate mm/yr']:+.3f} mm/yr", bg=RED, fg="#FFF", size=13)
        rx = 440
        d.text((rx, 56), "RISK RANKING", font=font(13), fill=hex_rgb(AMBER))
        for i, r in rank.head(5).iterrows():
            target_y = 84 + i * 46
            yy = 84 + (4 - i) * 46 + (target_y - (84 + (4 - i) * 46)) * clamp(t * 1.4, 0, 1)
            col = risk_band(r["Score"])[1]
            wpx = int(280 * r["Score"] / 100 * clamp(t * 1.2, 0, 1))
            d.rectangle([rx, yy, rx + 280, yy + 16], outline=hex_rgb(LINE))
            d.rectangle([rx, yy, rx + wpx, yy + 16], fill=hex_rgb(col))
            d.text((rx, yy + 20), f"P{r['Priority']} · {r['Element']} · {r['Score']:.0f}", font=font(10), fill=hex_rgb("#C9D4E8"))
        if k >= nF - 4:
            d.rounded_rectangle([250, 150, 560, 214], radius=10, outline=hex_rgb(AMBER), width=3)
            d.text((272, 162), "✓ REPORT READY — EXPORT ENABLED", font=font(16), fill=hex_rgb(AMBER))
            d.text((272, 188), f"F1 {bundle['f1_last']:.3f} · Δw err {bundle['wmae']:.3f} mm · reg {tw['rmse_after_mm']:.2f} mm · {bundle['total_s']:.1f} s",
                   font=font(12), fill=hex_rgb(GREEN))
        add(img, 6, "match")
    return frames, metas


@st.cache_data(max_entries=3, show_spinner=False)
def build_gif(site_key: str, seed: int, scale: float, _bundle: dict) -> bytes:
    frames, _ = build_frames(site_key, seed, scale, _bundle)
    ims = []
    for f in frames:
        im = Image.fromarray(f).resize((640, 360), Image.LANCZOS).convert("P", palette=ADAPTIVE_PALETTE, colors=128)
        ims.append(im)
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=130, loop=0, optimize=True)
    return buf.getvalue()


# ----------------------------------------------------------------- exports --
REPORT_CSS = """
body{font-family:'Segoe UI',sans-serif;background:#0B1220;color:#EDE9E0;margin:0;padding:32px;}
.wrap{max-width:960px;margin:0 auto;}
h1{font-size:1.6rem;background:linear-gradient(90deg,#FFB020,#2DD4FF);-webkit-background-clip:text;background-clip:text;color:transparent;}
h2{color:#FFCF70;border-bottom:1px solid #22304F;padding-bottom:6px;margin-top:28px;font-size:1.05rem;}
table{width:100%;border-collapse:collapse;font-size:.82rem;margin:10px 0;}
th{background:#16223A;color:#9FE8FF;text-align:left;padding:7px 9px;}
td{border-bottom:1px solid #22304F;padding:6px 9px;font-family:Consolas,monospace;}
.banner{background:rgba(255,176,32,.12);border:1px solid rgba(255,176,32,.5);border-radius:10px;padding:10px 14px;font-size:.8rem;color:#FFCF70;}
.card{background:#111A2E;border:1px solid #22304F;border-radius:12px;padding:14px 16px;margin:10px 0;}
.bar{height:14px;border-radius:7px;background:#16223A;overflow:hidden;}
.bar>div{height:100%;}
img{max-width:100%;border-radius:10px;border:1px solid #22304F;}
.small{font-size:.72rem;color:#8B93A7;}
"""


@st.cache_data(max_entries=4, show_spinner=False)
def build_report(site_key: str, seed: int, scale: float, asof: int, gsd_override: float, _bundle: dict) -> bytes:
    bundle = _bundle
    cfg = SITES[site_key]
    df = assemble_tracks(bundle, gsd_override, asof)
    rank = element_ranking(df, site_key)
    ov = compose_overlay(bundle, asof, dict(mask=True, skel=True, heat=False, labels=True,
                                            defects=True, targets=True), 0.0, 0.0, gsd_override, True)
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=130)
    fig.patch.set_facecolor("#0B1220"); ax.set_facecolor("#111A2E")
    for i, r in df.iterrows():
        vs = sorted(r["_widths"])
        ax.plot([VISITS[v]["years"] for v in vs], [r["_widths"][v] for v in vs],
                marker="o", color=CHART_HUES[i % 8], label=r["Crack"], lw=2)
    ax.axhline(SERVICE_LIMIT_MM, color=RED, ls="--", lw=1)
    ax.set_xlabel("Years since baseline"); ax.set_ylabel("Width (mm)")
    ax.tick_params(colors="#C9D4E8"); ax.xaxis.label.set_color("#C9D4E8"); ax.yaxis.label.set_color("#C9D4E8")
    for s in ax.spines.values():
        s.set_color("#22304F")
    ax.grid(color="#1E2A44"); ax.legend(facecolor="#16223A", labelcolor="#EDE9E0", fontsize=8)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    chart64 = base64.b64encode(buf.getvalue()).decode()
    rows_html = "".join(
        f"<tr><td>{r['Crack']}</td><td>{r['Element']}</td><td>{r['Width mm']:.3f} ±{r['±σ']:.3f}</td>"
        f"<td>{r['Rate mm/yr']:+.3f}</td><td>{r['Length mm']:.1f}</td><td>{r['Conf']:.2f}</td>"
        f"<td style='color:{r['_color']}'>{r['Risk']:.0f} {r['Band']}</td><td>{r['Status']}</td></tr>"
        for _, r in df.iterrows())
    rank_html = "".join(
        f"<div class='card'><b>P{r['Priority']} · {r['Element']}</b> — {r['Score']:.0f} ({r['Band']})"
        f"<div class='bar'><div style='width:{r['Score']}%;background:{risk_band(r['Score'])[1]}'></div></div>"
        f"<span class='small'>{r['Source']} · {r['Cracks']} crack(s)</span></div>"
        for _, r in rank.iterrows())
    top = df.sort_values("Risk", ascending=False).iloc[0] if len(df) else None
    rec = (f"<div class='card'><b>Priority 1 — {top['Crack']} on {top['Element']}</b>: width {top['Width mm']:.2f} mm, "
           f"growth {top['_rate']:+.3f} mm/yr. Install tell-tale crack monitors, schedule structural review within 30 days, "
           f"re-inspect at 6-month interval.</div>"
           f"<div class='card'><b>Priority 2 — corrosion / spalling zones</b>: map extent, sound for delamination, "
           f"seal and patch after review. Continue annual monitoring of stable hairlines.</div>") if top is not None else ""
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>CrackTrack Report</title>
<style>{REPORT_CSS}</style></head><body><div class="wrap">
<div class="banner">⚠ SYNTHETIC DEMO DATA — decision-support only. Not a certified structural assessment.</div>
<h1>CrackTrack · Inspection Report</h1>
<p class="small">{cfg['name']} · {cfg['kind']} · owner {cfg['owner']} · assessment as of {VISITS[asof]['date']}
 · run hash <b>{bundle['hash']}</b> · seed {seed} · processing scale {scale}</p>
<h2>1 · Registered measurement overlay ({VISITS[asof]['label']})</h2>
<img src="data:image/png;base64,{b64_png(ov)}">
<h2>2 · Metric crack register</h2>
<table><tr><th>ID</th><th>Element</th><th>Width mm</th><th>Rate mm/yr</th><th>Length mm</th><th>Conf</th><th>Risk</th><th>Status</th></tr>{rows_html}</table>
<h2>3 · Growth history</h2><img src="data:image/png;base64,{chart64}">
<h2>4 · Risk-ranked elements</h2>{rank_html}
<h2>5 · Maintenance recommendations</h2>{rec}
<h2>6 · Method & uncertainty</h2>
<div class="card small">Coded survey targets (84.0 mm baseline) fix scale per visit; similarity registration residual
 {bundle['reg_mm']:.3f} mm (image plane), ICP twin residual {bundle['twin']['rmse_after_mm']:.2f} mm.
 Widths from sub-pixel intensity profiles normal to the skeleton; σ_w = √((0.35·GSD)² + (0.06·w)²), inflated on marginal-quality frames.
 Segmentation F1 (1 px tolerance) {bundle['f1_last']:.3f}; width MAE {bundle['wmae']:.3f} mm; pipeline {bundle['total_s']:.2f} s CPU.
 Risk = 100·crit·(0.45·w/0.5 + 0.35·rate/0.06 + 0.10·L/60 + 0.10·(1−conf)), clipped to [0,1] per term.
 Known failure modes: hairlines below ~1.5×GSD, shadow edges, merged branches. Human review required for conf &lt; 0.75.</div>
<p class="small">CrackTrack CV-09 · classical baseline segmenter (vesselness) — trained U-Net/SegFormer exports to ONNX behind the same interface.
 Data: 100% procedural synthetic textures (CC0). Public roadmap sets (SDNET2018 / CRACK500 / DeepCrack) are research-licensed; verify terms before use.</p>
</div></body></html>"""
    return html.encode()


def build_csv(bundle: dict, gsd_override: float) -> bytes:
    rows = []
    for tr in bundle["tracks"]:
        for v, j in tr["comps"].items():
            c = bundle["visits"][v]["comps"][j]
            g = gsd_override if gsd_override > 0 else bundle["visits"][v]["gsd_eff"]
            sig = math.sqrt((0.35 * g) ** 2 + (0.06 * c["w_px"] * g) ** 2)
            rows.append({"crack_id": tr["cid"], "element": tr["element"], "visit": VISITS[v]["date"],
                         "width_mm": round(c["w_px"] * g, 4), "sigma_mm": round(sig, 4),
                         "length_mm": round(c["len_mm"], 2), "confidence": round(c["conf"], 3),
                         "gsd_mm_px": round(g, 4), "gate": bundle["visits"][v]["gate"]["status"]})
    return pd.DataFrame(rows).to_csv(index=False).encode()


def build_json(bundle: dict, asof: int, gsd_override: float) -> bytes:
    df = assemble_tracks(bundle, gsd_override, asof)
    payload = {"job_id": f"ct-{bundle['hash']}", "status": "succeeded",
               "site": SITES[bundle["site"]]["name"], "as_of": VISITS[asof]["date"],
               "model": {"segmenter": "vesselness-baseline v0.9 (ONNX-ready interface)", "seed": bundle["seed"]},
               "metrics": {"f1": round(bundle["f1_last"], 4), "width_mae_mm": round(bundle["wmae"], 4),
                           "registration_mm": round(bundle["reg_mm"], 4),
                           "twin_icp_mm": round(bundle["twin"]["rmse_after_mm"], 3),
                           "time_s": round(bundle["total_s"], 2)},
               "cracks": [{"id": r["Crack"], "element": r["Element"], "width_mm": r["Width mm"],
                           "sigma_mm": r["±σ"], "rate_mm_yr": r["Rate mm/yr"], "risk": r["Risk"],
                           "band": r["Band"], "status": r["Status"]} for _, r in df.iterrows()],
               "reproducibility": {"content_hash": bundle["hash"], "scale": bundle["scale"]},
               "disclaimer": "synthetic demo · decision support only"}
    return json.dumps(payload, indent=2).encode()


def build_twin_json(bundle: dict, asof: int, gsd_override: float) -> bytes:
    df = assemble_tracks(bundle, gsd_override, asof)
    cfg = SITES[bundle["site"]]
    cracks = []
    for i, tr in enumerate(bundle["tracks"]):
        if asof not in tr["comps"]:
            continue
        gi = min(i, len(cfg["cracks"]) - 1)
        r = df[df["Crack"] == tr["cid"]]
        cracks.append({"id": tr["cid"], "element": tr["element"],
                       "polyline_m": crack_to_3d(crack_polyline(cfg["cracks"][gi], asof)).round(5).tolist(),
                       "width_mm": float(r["Width mm"].iloc[0]) if len(r) else None,
                       "risk": float(r["Risk"].iloc[0]) if len(r) else None})
    tw = bundle["twin"]
    return json.dumps({"structure": cfg["name"], "as_of": VISITS[asof]["date"],
                       "registration": {"R": tw["R"].round(6).tolist(), "t_m": tw["t"].round(6).tolist(),
                                        "icp_rmse_mm": round(tw["rmse_after_mm"], 3)},
                       "cracks": cracks, "content_hash": bundle["hash"]}, indent=2).encode()


# -------------------------------------------------------------- UI helpers --
def kpi(label: str, val: str, sub: str, acc: str, delta: str = "", delay: float = 0.0) -> str:
    d = f'<div class="k-delta">{delta}</div>' if delta else ""
    return (f'<div class="kpi rise" style="--acc:{acc};animation-delay:{delay}s">'
            f'<div class="k-label">{label}</div><div class="k-val">{val}</div>'
            f'<div class="k-sub">{sub}</div>{d}</div>')


def sec(title: str, hint: str = ""):
    st.markdown(f'<div class="sec rise"><div class="bar"></div><h3>{title}</h3>'
                f'<span class="hint">{hint}</span></div>', unsafe_allow_html=True)


def chip(txt: str, cls: str = "") -> str:
    return f'<span class="chip {cls}">{txt}</span>'


LOGO_SVG = """<svg width="34" height="34" viewBox="0 0 40 40" fill="none">
<path d="M20 2 36 11v18L20 38 4 29V11Z" stroke="#FFB020" stroke-width="2.4" fill="rgba(255,176,32,.08)"/>
<path d="M13 8l4 8-3 5 6 6-2 6" stroke="#2DD4FF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M27 12l-3 6 4 4" stroke="#FF5CF0" stroke-width="2" stroke-linecap="round"/>
</svg>"""


# ------------------------------------------------------------ state & side --
def init_state():
    defaults = dict(site="RVS", seed=42, scale=1.0, conf_min=0.55, min_len=4.0,
                    gsd_override=0.0, ov_mask=True, ov_skel=True, ov_heat=False, ov_labels=True,
                    ov_defects=True, ov_targets=True, show_unc=True, speed=1.0, loop=False,
                    sim_idx=0, sim_running=True, sim_done=False, sim_acc=0.0, sim_tick=0,
                    asof=3, gif_requested=False, prev_key=None, twin_cam_rev="twin",
                    twin_camera=None, sim_n=66)
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_sim():
    st.session_state.sim_idx = 0
    st.session_state.sim_running = True
    st.session_state.sim_done = False
    st.session_state.sim_acc = 0.0
    st.session_state.gif_requested = False


def on_scrub():
    idx = int(st.session_state.sim_scrub)
    st.session_state.sim_idx = idx
    st.session_state.sim_running = False
    st.session_state.sim_done = idx >= st.session_state.get("sim_n", 66) - 1
    if st.session_state.sim_done:
        st.session_state.gif_requested = True


def do_reset():
    for k, v in dict(conf_min=0.55, min_len=4.0, gsd_override=0.0, scale=1.0,
                     ov_mask=True, ov_skel=True, ov_heat=False, ov_labels=True,
                     ov_defects=True, ov_targets=True, show_unc=True, speed=1.0,
                     loop=False, seed=42, asof=3).items():
        st.session_state[k] = v
    reset_sim()
    log_event("console.reset", "defaults restored")


def do_randomize():
    st.session_state.seed = int(np.random.default_rng().integers(1, 9999))
    reset_sim()
    log_event("seed.randomize", str(st.session_state.seed))


init_state()

with st.sidebar:
    st.markdown(f'<div class="ct-logo">{LOGO_SVG}<div><div class="ct-title">CrackTrack</div>'
                f'<div class="ct-sub">CV-09 · Mission Control</div></div></div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Detection")
    st.slider("Confidence review filter", 0.30, 0.95, key="conf_min", step=0.01,
              help="Cracks below this confidence are hidden from overlays and sent to the review queue.")
    st.slider("Min crack length (mm)", 2.0, 20.0, key="min_len", step=0.5)
    st.number_input("GSD override (mm/px, 0 = auto from targets)", 0.0, 0.5, key="gsd_override",
                    step=0.005, format="%.3f")
    st.selectbox("Processing scale", [1.0, 0.75, 0.5], key="scale",
                 format_func=lambda s: {1.0: "Full · 768×512", 0.75: "Balanced · 576×384",
                                        0.5: "Fast · lower seg resolution, higher σ"}[s])
    st.markdown("### Overlays")
    st.toggle("Crack masks", key="ov_mask")
    st.toggle("Skeletons", key="ov_skel")
    st.toggle("Vesselness heat-map", key="ov_heat")
    st.toggle("Width labels", key="ov_labels")
    st.toggle("Spalling / corrosion", key="ov_defects")
    st.toggle("Survey targets", key="ov_targets")
    st.toggle("Uncertainty ±σ", key="show_unc")
    st.markdown("### Simulation")
    st.selectbox("Playback speed", [0.5, 1.0, 2.0], key="speed",
                 format_func=lambda s: {0.5: "Cinematic · 0.5×", 1.0: "Standard · 1×", 2.0: "Fast · 2×"}[s])
    st.toggle("Loop demo", key="loop")
    st.markdown("### Actions")
    c1, c2 = st.columns(2)
    c1.button("🎲 Randomize", on_click=do_randomize, **W_BTN)
    c2.button("↺ Reset", on_click=do_reset, **W_BTN)
    st.markdown("---")
    st.caption("CPU-only · offline · synthetic seeded data · SQLite audit at "
               f"`{DB_PATH}` (500-event retention). No API keys, no telemetry.")

# ------------------------------------------------------------------ header --
site_key = st.session_state.site
cfg = SITES[site_key]
st.markdown(f"""
<div class="ct-top rise">
  <div class="ct-logo">{LOGO_SVG}
    <div><div class="ct-title">CrackTrack</div>
    <div class="ct-sub">Metric · registered · temporal</div></div></div>
  {chip('CV-09 · Infrastructure inspection', 'cyan')}
  {chip('SYNTHETIC DEMO DATA', 'amber')}
  {chip('vesselness baseline v0.9 · ONNX-ready', '')}
  {chip(f"seed {st.session_state.seed}", 'mag')}
  <span style="margin-left:auto"></span>
  <span class="chip green"><span class="dot {'live' if st.session_state.sim_running else 'idle'}"></span>
  {'LIVE RUN' if st.session_state.sim_running else 'STANDBY'}</span>
</div>""", unsafe_allow_html=True)

h1, h2, h3 = st.columns([2.2, 2.6, 1.4])
with h1:
    st.selectbox("Structure", list(SITES), key="site", format_func=lambda k: SITES[k]["name"])
with h2:
    st.select_slider("Assessment timeline — risk & twin computed as of visit",
                     options=list(range(4)), key="asof",
                     format_func=lambda v: f"{VISITS[v]['label']}  ({VISITS[v]['date']})")
with h3:
    st.markdown(f"<div style='padding-top:6px'>{chip(cfg['kind'], 'cyan')}<br>"
                f"<span style='font-size:.72rem;color:{MUTE}'>owner · {cfg['owner']}</span></div>",
                unsafe_allow_html=True)

site_key = st.session_state.site
cfg = SITES[site_key]
cur_key = (site_key, st.session_state.seed, st.session_state.scale)
if st.session_state.prev_key != cur_key:
    if st.session_state.prev_key is not None:
        reset_sim()
        for k in ("twin_els", "reg_table", "studio_a", "studio_b"):
            st.session_state.pop(k, None)
        log_event("pipeline.run", f"{site_key} seed={st.session_state.seed} scale={st.session_state.scale}")
    st.session_state.prev_key = cur_key

with st.status("Booting CrackTrack — rendering synthetic site & running vision pipeline…", expanded=False) as boot:
    bundle = run_pipeline(site_key, st.session_state.seed, st.session_state.scale)
    frames, frame_metas = build_frames(site_key, st.session_state.seed, st.session_state.scale, bundle)
    st.session_state.sim_n = len(frames)
    boot.update(label=f"Pipeline complete · {bundle['total_s']:.1f} s · "
                      f"{len(bundle['visits'])} visits registered · hash {bundle['hash']}", state="complete")

if st.session_state.sim_idx >= len(frames):
    st.session_state.sim_idx = len(frames) - 1

asof = st.session_state.asof
gsv = st.session_state.gsd_override
df_asof = assemble_tracks(bundle, gsv, asof)
rank = element_ranking(df_asof, site_key)
toggles = dict(mask=st.session_state.ov_mask, skel=st.session_state.ov_skel,
               heat=st.session_state.ov_heat, labels=st.session_state.ov_labels,
               defects=st.session_state.ov_defects, targets=st.session_state.ov_targets)


# ------------------------------------------------------------- sim fragment --
@st.fragment(run_every=0.25)
def sim_player():
    n = len(frames)
    if st.session_state.sim_running and not st.session_state.sim_done:
        st.session_state.sim_acc += st.session_state.speed
        steps = int(st.session_state.sim_acc)
        st.session_state.sim_acc -= steps
        st.session_state.sim_idx = min(st.session_state.sim_idx + steps, n - 1)
        if st.session_state.sim_idx >= n - 1:
            st.session_state.sim_done = True
            st.session_state.sim_running = False
            st.session_state.gif_requested = True
    elif st.session_state.sim_done and st.session_state.loop:
        reset_sim()
    idx = st.session_state.sim_idx
    meta = frame_metas[idx]
    st.markdown('<div class="player-frame">', unsafe_allow_html=True)
    st.image(frames[idx])
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption(f"**{STAGES[meta['stage']][0]}** — {NARR[meta['stage']]}")
    st.session_state.sim_scrub = idx
    st.slider("Demo timeline", 0, n - 1, key="sim_scrub", on_change=on_scrub, label_visibility="collapsed")
    b1, b2, b3, b4 = st.columns([1, 1, 1, 1.6])
    if b1.button("⏸ Pause" if st.session_state.sim_running else "▶ Play", type="primary", **W_BTN):
        if st.session_state.sim_done:
            reset_sim()
        else:
            st.session_state.sim_running = not st.session_state.sim_running
    if b2.button("↻ Restart", **W_BTN):
        reset_sim()
    if b3.button("⏭ Skip to result", **W_BTN):
        st.session_state.sim_idx = n - 1
        st.session_state.sim_done = True
        st.session_state.sim_running = False
        st.session_state.gif_requested = True
    with b4:
        if st.session_state.gif_requested:
            gif = build_gif(site_key, st.session_state.seed, st.session_state.scale, bundle)
            st.download_button("⬇ Demo clip (GIF)", gif, file_name=f"cracktrack_demo_{site_key}.gif",
                               mime="image/gif", on_click=log_event, args=("export.gif", site_key), **W_DL)
        else:
            if st.button("🎬 Prepare demo clip", **W_BTN):
                st.session_state.gif_requested = True
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frame", f"{idx + 1}/{n}")
    m2.metric("Stage latency", f"{meta['lat_ms']:.0f} ms")
    m3.metric("SfM points", f"{meta['pts']:,}")
    m4.metric("Mean confidence", f"{meta['conf']:.2f}")
    st.progress((idx + 1) / n)
    strip = ""
    for i, (nm, io_, ic) in enumerate(STAGES):
        cls = "on" if i == meta["stage"] else ("done" if i < meta["stage"] else "")
        strip += (f'<div class="stage {cls}"><div class="s-name">{ic} {nm}</div>'
                  f'<div class="s-io">{io_}</div></div>')
    st.markdown(f'<div class="stage-strip">{strip}</div>', unsafe_allow_html=True)


# -------------------------------------------------------------------- tabs --
tab_live, tab_studio, tab_twin, tab_risk, tab_eval, tab_review = st.tabs(
    ["🛰️ Live Inspection", "📏 Measurement Studio", "🧊 3D Digital Twin",
     "📋 Risk & Report", "🧪 Evaluation", "🧑‍⚖️ Review Queue"])

with tab_live:
    sec("Live inspection simulation", "auto-started · scrub, pause, replay · every number below is computed by the pipeline")
    lk, lr = st.columns([2.1, 1])
    with lk:
        sim_player()
    with lr:
        v3 = bundle["visits"][3]
        tw = bundle["twin"]
        st.markdown('<div class="kpi-row" style="grid-template-columns:1fr 1fr;">'
                    + kpi("Segmentation F1", f"{bundle['f1_last']:.3f}", "1 px tolerance vs GT", GREEN, "target ≥ 0.90", 0)
                    + kpi("Width MAE", f"{bundle['wmae']:.3f} mm", "vs calibrated truth", AMBER, "target ≤ 0.05 mm", .06)
                    + kpi("Registration", f"{tw['rmse_after_mm']:.2f} mm", f"ICP twin · image {bundle['reg_mm']:.3f} mm", CYAN, "", .12)
                    + kpi("Time / inspection", f"{bundle['total_s']:.1f} s", "CPU · 4 visits end-to-end", MAGENTA, "manual ≈ 45 min", .18)
                    + "</div>", unsafe_allow_html=True)
        sec("Pipeline architecture", "versioned modules · typed I/O")
        lat = bundle["times"]
        arch = ""
        nodes = [("Drone video", "frames[] · v0.9", lat.get("ingest+render", 0)),
                 ("Photogrammetry", "cloud · targets · v0.9", lat.get("quality+calib", 0)),
                 ("Crack segmenter", "mask+heat · v0.9", lat.get("segment", 0)),
                 ("Skeleton / width", "mm ±σ · v0.9", lat.get("measure+register", 0)),
                 ("Cross-visit matcher", "tracks · v0.9", lat.get("match", 0)),
                 ("Risk report", "priorities · v0.9", lat.get("twin_icp", 0))]
        for i, (nm, io_, lt) in enumerate(nodes):
            arch += (f'<div class="node rise" style="animation-delay:{i * 0.05}s"><b>{nm}</b>'
                     f'<span>{io_}</span><span style="color:#9FE8FF">{lt * 1000:.0f} ms</span></div>')
            if i < len(nodes) - 1:
                arch += '<div class="arr">→</div>'
        st.markdown(f'<div class="arch">{arch}</div>', unsafe_allow_html=True)
        st.markdown('<div class="note">Every prediction carries confidence + explanation artefacts '
                    '(mask, vesselness heat-map, matched exemplar). Low-confidence cases route to the '
                    '<b>Review Queue</b> and feed an active-learning export.</div>', unsafe_allow_html=True)
        gate_rows = [{"Visit": VISITS[v]["label"],
                      "Laplacian var": round(bundle["visits"][v]["gate"]["lap"], 1),
                      "Luma": round(bundle["visits"][v]["gate"]["luma"], 1),
                      "Gate": bundle["visits"][v]["gate"]["status"],
                      "GSD mm/px": round(bundle["visits"][v]["gsd_eff"], 4),
                      "Targets": "4/4" if bundle["visits"][v]["targets"]["ok"] else "fallback"}
                     for v in range(4)]
        st.dataframe(pd.DataFrame(gate_rows), hide_index=True, **W_DF)

with tab_studio:
    sec("Side-by-side registered measurement", "overlays follow the sidebar controls live")
    cA, cB = st.columns(2)
    with cA:
        va = st.selectbox("Visit A (baseline)", list(range(4)), index=max(0, asof - 1),
                          format_func=lambda v: VISITS[v]["label"], key="studio_a")
        img_a = compose_overlay(bundle, va, toggles, st.session_state.conf_min,
                                st.session_state.min_len, gsv, st.session_state.show_unc)
        st.image(img_a)
    with cB:
        vb = st.selectbox("Visit B (current)", list(range(4)), index=asof,
                          format_func=lambda v: VISITS[v]["label"], key="studio_b")
        img_b = compose_overlay(bundle, vb, toggles, st.session_state.conf_min,
                                st.session_state.min_len, gsv, st.session_state.show_unc)
        st.image(img_b)
    if gsv > 0:
        st.markdown(f'<div class="note warn">Manual GSD override active ({gsv:.3f} mm/px). '
                    f'Coded targets report {bundle["visits"][vb]["gsd_eff"]:.4f} mm/px — override is for '
                    f'what-if calibration analysis only.</div>', unsafe_allow_html=True)
    sec("Crack register — matched across visits", "click a row for caliper detail & growth evidence")
    pair_rows = []
    for tr in bundle["tracks"]:
        if vb not in tr["comps"]:
            continue
        cb = bundle["visits"][vb]["comps"][tr["comps"][vb]]
        gb = gsv if gsv > 0 else bundle["visits"][vb]["gsd_eff"]
        if cb["conf"] < st.session_state.conf_min or cb["len_mm"] < st.session_state.min_len:
            continue
        wb = cb["w_px"] * gb
        wa = None
        if va in tr["comps"]:
            ca = bundle["visits"][va]["comps"][tr["comps"][va]]
            ga = gsv if gsv > 0 else bundle["visits"][va]["gsd_eff"]
            wa = ca["w_px"] * ga
        span = max(VISITS[vb]["years"] - VISITS[va]["years"], 0.1)
        rate = (wb - wa) / span if wa is not None else None
        pair_rows.append({"Crack": tr["cid"], "Element": tr["element"],
                          f"W@{VISITS[va]['label'][:4]} mm": round(wa, 3) if wa else None,
                          f"W@{VISITS[vb]['label'][:4]} mm": round(wb, 3),
                          "Δ mm": round(wb - wa, 3) if wa else None,
                          "mm/yr": round(rate, 3) if rate is not None else None,
                          "Conf": round(cb["conf"], 2),
                          "Match": "matched" if wa is not None else "NEW"})
    pair_df = pd.DataFrame(pair_rows)
    sel_cid = None
    if len(pair_df):
        st.dataframe(pair_df, hide_index=True, on_select="rerun", selection_mode="single-row",
                     key="reg_table", column_config={"Conf": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")}, **W_DF)
        sel = st.session_state.get("reg_table")
        try:
            rows = list(sel.selection.rows) if sel is not None else []
        except Exception:
            rows = []
        sel_cid = pair_df.iloc[rows[0]]["Crack"] if rows and rows[0] < len(pair_df) else pair_df.iloc[0]["Crack"]
    else:
        st.info("No cracks pass the current confidence / length filters. Lower the sidebar filters to see detections.")
    if sel_cid is not None:
        tr = next(t for t in bundle["tracks"] if t["cid"] == sel_cid)
        sec(f"Caliper detail — {sel_cid}", "sub-pixel intensity profile · ×5 zoom")
        z1, z2, z3 = st.columns([1, 1, 1.6])
        for col, v in [(z1, va), (z2, vb)]:
            with col:
                if v in tr["comps"]:
                    comp = bundle["visits"][v]["comps"][tr["comps"][v]]
                    cx, cy = comp["centroid"]
                    r = 42
                    x0, x1 = int(clamp(cx - r, 0, W - 2 * r)), int(clamp(cx + r, 2 * r, W))
                    y0, y1 = int(clamp(cy - r, 0, H - 2 * r)), int(clamp(cy + r, 2 * r, H))
                    crop = compose_overlay(bundle, v, dict(mask=False, skel=True, heat=False,
                                                           labels=False, defects=False, targets=False),
                                           0, 0, gsv, False)[y0:y1, x0:x1]
                    crop = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
                    st.image(crop, caption=f"{VISITS[v]['label']} · skeleton in magenta")
                else:
                    st.markdown(f'<div class="note">Not present at {VISITS[v]["label"]} '
                                f'(first seen {VISITS[tr["first"]]["label"]}).</div>', unsafe_allow_html=True)
        with z3:
            row = df_asof[df_asof["Crack"] == sel_cid]
            st.plotly_chart(growth_fig(df_asof, sel_cid, st.session_state.show_unc), config={"displayModeBar": False}, **W_PLT)
        if len(row):
            r = row.iloc[0]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Width now", f"{r['Width mm']:.3f} mm", f"±{r['±σ']:.3f}")
            e2.metric("Growth rate", f"{r['Rate mm/yr']:+.3f} mm/yr")
            e3.metric("Risk", f"{r['Risk']:.0f}", r["Band"])
            e4.metric("Length", f"{r['Length mm']:.1f} mm")
            if va in tr["comps"] and vb in tr["comps"]:
                ca = bundle["visits"][va]["comps"][tr["comps"][va]]
                cb = bundle["visits"][vb]["comps"][tr["comps"][vb]]
                M_a = np.vstack([bundle["visits"][va]["reg"]["M"], [0, 0, 1]])
                M_b = np.vstack([bundle["visits"][vb]["reg"]["M"], [0, 0, 1]])
                pa0 = apply_affine(M_a, np.array(ca["centroid"]))
                pb0 = apply_affine(M_b, np.array(cb["centroid"]))
                gsd0 = bundle["visits"][0]["gsd_eff"]
                dist_mm = float(np.linalg.norm(pa0 - pb0)) * gsd0
                da = abs(ca["angle"] - cb["angle"]); da = min(da, 180 - da)
                st.markdown(f'<div class="note">Match evidence · registered centroid distance '
                            f'<b>{dist_mm:.2f} mm</b> · orientation Δ <b>{da:.1f}°</b> · '
                            f'Hungarian assignment gate 14 mm-equivalent. '
                            f'Trend: <b>{r["Trend"]}</b> · status <b>{r["Status"]}</b>.</div>',
                            unsafe_allow_html=True)

with tab_twin:
    sec("3D digital twin — registered crack geometry", "drag to orbit · scroll to zoom · Plotly WebGL")
    tw = bundle["twin"]
    t1, t2, t3 = st.columns([1.4, 1.4, 2.2])
    with t1:
        reg_view = st.radio("Registration view", ["Aligned (ICP result)", "Show misalignment"], key="twin_reg")
    with t2:
        els = sorted(set(df_asof["Element"])) if len(df_asof) else []
        el_sel = st.multiselect("Elements", els, default=els, key="twin_els")
        op = st.slider("Cloud opacity", 0.15, 1.0, 0.55, 0.05, key="twin_op")
    with t3:
        p1, p2, p3, p4 = st.columns(4)
        cams = {"Front": dict(eye=dict(x=0.0, y=-2.2, z=0.4)),
                "Side": dict(eye=dict(x=2.2, y=0.0, z=0.4)),
                "Top": dict(eye=dict(x=0.01, y=0.01, z=2.6)),
                "Hero": dict(eye=dict(x=1.6, y=-1.6, z=0.7))}
        for btn, (nm, cam) in zip([p1, p2, p3, p4], cams.items()):
            if btn.button(nm, key=f"cam_{nm}", **W_BTN):
                st.session_state.twin_camera = cam
                st.session_state.twin_cam_rev = f"twin_{nm}_{time.time()}"
        st.download_button("⬇ Twin export (JSON)", build_twin_json(bundle, asof, gsv),
                           file_name=f"cracktrack_twin_{site_key}_{VISITS[asof]['date']}.json",
                           mime="application/json", on_click=log_event, args=("export.twin", site_key), **W_DL)
    st.plotly_chart(twin_fig(bundle, asof, df_asof, reg_view == "Show misalignment",
                             el_sel or els, op, st.session_state.twin_camera,
                             st.session_state.twin_cam_rev), config={"displayModeBar": False}, **W_PLT)
    i1, i2, i3, i4 = st.columns([1, 1, 1, 2])
    i1.metric("ICP RMSE before", f"{tw['rmse_before_mm']:.2f} mm")
    i2.metric("ICP RMSE after", f"{tw['rmse_after_mm']:.2f} mm", "−97%", delta_color="normal")
    i3.metric("Image-plane residual", f"{bundle['reg_mm']:.3f} mm")
    with i4:
        st.plotly_chart(icp_fig(tw["rmse_hist"]), config={"displayModeBar": False}, **W_PLT)
    with st.expander("Recovered rigid transform (visit-4 → visit-1)"):
        st.code(json.dumps({"R": tw["R"].round(5).tolist(), "t_m": tw["t"].round(5).tolist()}, indent=2), language="json")
    st.markdown('<div class="note">Toy point cloud (2,020 pts) stands in for COLMAP/Open3D SfM+MVS output. '
                'ICP (KD-tree + SVD Procrustes, 15 iterations) runs live on every pipeline build; '
                'crack polylines are projected onto the Ø1.2 m shaft in metric space.</div>', unsafe_allow_html=True)

with tab_risk:
    sec(f"Risk ranking — as of {VISITS[asof]['date']}", "transparent score · maintenance priorities")
    r1, r2 = st.columns([1.7, 1])
    with r1:
        st.plotly_chart(risk_bar_fig(rank), config={"displayModeBar": False}, **W_PLT)
        st.dataframe(rank[["Priority", "Element", "Score", "Band", "Cracks", "Max width mm", "Source"]], hide_index=True, **W_DF)
    with r2:
        if len(df_asof):
            top = df_asof.sort_values("Risk", ascending=False).iloc[0]
            sw = clamp(top["Width mm"] / 0.5, 0, 1); sr = clamp(top["_rate"] / 0.06, 0, 1)
            st.markdown(f"""
<div class="rec rise"><b>Score anatomy — {top['Crack']} ({top['Element']})</b>
<div class="meta">100 × crit {top['_crit']:.2f} × (0.45·width + 0.35·growth + 0.10·length + 0.10·(1−conf))</div>
<table style="width:100%;font-size:.78rem;margin-top:8px">
<tr><td>Width term</td><td class="mono">{sw:.2f}</td><td style="color:{AMBER}">{0.45 * sw * 100 * top['_crit']:.1f} pts</td></tr>
<tr><td>Growth term</td><td class="mono">{sr:.2f}</td><td style="color:{RUST}">{0.35 * sr * 100 * top['_crit']:.1f} pts</td></tr>
<tr><td>Length term</td><td class="mono">{clamp(top['Length mm'] / 60, 0, 1):.2f}</td><td style="color:{CYAN}">{0.10 * clamp(top['Length mm'] / 60, 0, 1) * 100 * top['_crit']:.1f} pts</td></tr>
<tr><td>Uncertainty term</td><td class="mono">{1 - top['_conf']:.2f}</td><td style="color:{VIOLET}">{0.10 * (1 - top['_conf']) * 100 * top['_crit']:.1f} pts</td></tr>
</table></div>""", unsafe_allow_html=True)
        st.markdown(f"""
<div class="rec rise"><b>Priority 1 — instrument & review</b><div class="meta">
Install tell-tale monitors on the fastest-growing crack; structural review within 30 days;
re-inspect at 6-month interval. Growth {df_asof['Rate mm/yr'].max() if len(df_asof) else 0:+.3f} mm/yr.</div></div>
<div class="rec rise"><b>Priority 2 — durability works</b><div class="meta">
Map corrosion staining & spalling extent, hammer-sound for delamination, seal after engineer sign-off.</div></div>
<div class="rec rise"><b>Monitor</b><div class="meta">
Stable hairlines stay on the annual cycle; new cracks get a baseline visit within 90 days.</div></div>""", unsafe_allow_html=True)
    sec("Export inspection report", "self-contained HTML · CSV · API-shaped JSON")
    rep_html = build_report(site_key, st.session_state.seed, st.session_state.scale, asof, gsv, bundle)
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("⬇ HTML report", rep_html, file_name=f"cracktrack_report_{site_key}_{VISITS[asof]['date']}.html",
                       mime="text/html", type="primary", on_click=log_event,
                       args=("export.report", f"{site_key} @ {VISITS[asof]['date']}"), **W_DL)
    d2.download_button("⬇ Measurements CSV", build_csv(bundle, gsv), file_name=f"cracktrack_measurements_{site_key}.csv",
                       mime="text/csv", on_click=log_event, args=("export.csv", site_key), **W_DL)
    d3.download_button("⬇ Results JSON", build_json(bundle, asof, gsv), file_name=f"cracktrack_results_{site_key}.json",
                       mime="application/json", on_click=log_event, args=("export.json", site_key), **W_DL)
    d4.download_button("⬇ Demo clip (GIF)", build_gif(site_key, st.session_state.seed, st.session_state.scale, bundle),
                       file_name=f"cracktrack_demo_{site_key}.gif", mime="image/gif",
                       on_click=log_event, args=("export.gif", site_key), **W_DL)
    with st.expander("Report preview (embedded, current state)"):
        st_components.html(rep_html.decode(), height=640, scrolling=True)
    with st.expander("API contract — FastAPI service this console mirrors"):
        st.markdown("""
| Endpoint | Purpose |
|---|---|
| `POST /v1/cracktrack/analyze` | upload image/video (multipart) or URL → job id |
| `GET /v1/cracktrack/jobs/{id}` | status, results JSON + overlay URLs |
| `POST /v1/cracktrack/jobs/{id}/review` | human corrections → active-learning queue |
| `GET /v1/cracktrack/metrics` | accuracy, drift & latency snapshot |

OAuth2/JWT · rate limits · OpenAPI 3.1 · webhooks on completion · gRPC streaming option.
""")
        st.code(build_json(bundle, asof, gsv).decode(), language="json")
    with st.expander("Program roadmap"):
        st.markdown("""
**Weeks 1–2** task & error costs, licence register, gold set (300–1,000 expert-verified images) ·
**3–4** classical baseline + metric harness with slice reports *(this console)* ·
**5–7** train U-Net/SegFormer, augmentation & synthetic overlays ·
**8–9** calibration, uncertainty, explanations, matcher robustness ·
**10–12** review UI, ONNX export & CPU latency tuning, v0.1 release.
**Q1** spalling/corrosion models · **Q2** resolution-driven uncertainty · **Q3** digital-twin integration ·
**Q4** plugin ecosystem, SOC 2, design-partner pilots.
""")

with tab_eval:
    sec("Gold-set evaluation harness", "synthetic gold set · per-slice · calibration · robustness · failure taxonomy")
    with st.spinner("Running gold-set harness — 12 slice variants + 6 robustness runs on CPU (cached after first run)…"):
        ev = run_eval(site_key, st.session_state.seed)
    slice_df = ev["rows"]
    f1_full = float(slice_df["F1 (full)"].mean())
    f1_base = float(slice_df["F1 (threshold baseline)"].mean())
    werr = float(slice_df["Width err mm"].dropna().mean())
    st.markdown('<div class="kpi-row">'
                + kpi("Crack segmentation F1", f"{f1_full:.3f}", f"12-slice mean · baseline {f1_base:.3f}", GREEN, f"+{f1_full - f1_base:.3f} vs threshold", 0)
                + kpi("Width error", f"{werr:.3f} mm", "MAE vs calibrated references", AMBER, "manual ±0.15 mm (illustrative)", .06)
                + kpi("Registration error", f"{bundle['twin']['rmse_after_mm']:.2f} mm", "ICP twin · coded targets fix scale", CYAN, "", .12)
                + kpi("Time per inspection", f"{bundle['total_s']:.1f} s", "CPU end-to-end · p95 image < 2 s target", MAGENTA, "", .18)
                + kpi("Calibration ECE", f"{ev['ece']:.3f}", "confidence vs empirical accuracy", VIOLET, "target ≤ 0.10", .24)
                + kpi("Data drift PSI", f"{bundle['psi']:.3f}", "vesselness histogram V1→V4", RUST, "OK < 0.10 · watch < 0.25", .3)
                + "</div>", unsafe_allow_html=True)
    e1, e2 = st.columns([1.5, 1])
    with e1:
        sec("Per-slice results", "minimum thresholds per slice before automation")
        styled = slice_df.style.background_gradient(subset=["F1 (full)"], cmap="RdYlGn", vmin=0.6, vmax=1.0).format(precision=3)
        st.dataframe(styled, hide_index=True, **W_DF)
        st.caption("Slices: lighting {overcast, direct-sun, shadow} × device {Mavic-3E, Phantom-4, handheld} "
                   "× GSD {0.125, 0.1875, 0.25 mm/px}. Full system = vesselness + morphology + sub-pixel profiles; "
                   "baseline = adaptive threshold only.")
    with e2:
        sec("Calibration reliability")
        st.plotly_chart(reliability_fig(ev), config={"displayModeBar": False}, **W_PLT)
    e3, e4 = st.columns(2)
    with e3:
        sec("Robustness suite", "width error under controlled degradation")
        st.plotly_chart(robust_fig(ev["robust"]), config={"displayModeBar": False}, **W_PLT)
    with e4:
        sec("Monitoring — drift", "per-site vesselness distribution shift")
        st.plotly_chart(hist_drift_fig(bundle), config={"displayModeBar": False}, **W_PLT)
        psi = bundle["psi"]
        cls = "green" if psi < 0.10 else ("amber" if psi < 0.25 else "red")
        st.markdown(chip(f"PSI {psi:.3f} · {'OK' if psi < 0.10 else ('WATCH' if psi < 0.25 else 'DRIFT')}", cls)
                    + " " + chip("shadow-mode before automated decisions", ""), unsafe_allow_html=True)
    sec("Failure taxonomy", "real counts from this harness run, with example evidence")
    f1c, f2c, f3c = st.columns(3)
    fails = [("miss", "Hairline below GSD limit", ev["failures"]["miss"],
              "Cracks thinner than ~1.5×GSD vanish at 0.25 mm/px. Mitigation: resolution-aware uncertainty, re-flight at closer standoff.", RED),
             ("fp", "Shadow / stain false positives", ev["failures"]["fp"],
              "Dark linear stains survive vesselness. Mitigation: blob-shape filter + confidence gate + human review queue.", AMBER),
             ("branch", "Merged-branch width bias", ev["failures"]["branch"],
              "Branch junctions inflate profile width. Mitigation: junction pruning + trimmed median of perpendicular profiles.", VIOLET)]
    for col, (key, title, count, desc, acc) in zip([f1c, f2c, f3c], fails):
        with col:
            st.markdown(f'<div class="kpi rise" style="--acc:{acc}"><div class="k-label">{title}</div>'
                        f'<div class="k-val">{count}</div><div class="k-sub">{desc}</div></div>', unsafe_allow_html=True)
            if key in ev["examples"]:
                st.image(ev["examples"][key])
    with st.expander("Data & licence register"):
        st.dataframe(pd.DataFrame([
            {"Dataset": "Synthetic-CrackTrack (this demo)", "Size": "procedural, unlimited", "Licence": "CC0 (generated)", "Status": "in use"},
            {"Dataset": "SDNET2018", "Size": "≈56k images", "Licence": "research use — verify terms", "Status": "roadmap"},
            {"Dataset": "CRACK500", "Size": "500 images + masks", "Licence": "research use — verify terms", "Status": "roadmap"},
            {"Dataset": "DeepCrack", "Size": "537 images", "Licence": "research use — verify terms", "Status": "roadmap"},
        ]), hide_index=True, **W_DF)
        st.caption("Annotation via CVAT / Label Studio with pre-labelling + active learning · DVC + FiftyOne "
                   "versioning · frozen held-out gold set · 95% CIs over 3+ seeds in the full harness.")

with tab_review:
    sec("Human-in-the-loop review queue", "low-confidence & flagged cases · corrections feed active learning")
    queue = df_asof[df_asof["Conf"] < 0.75] if len(df_asof) else df_asof
    q1, q2, q3 = st.columns(3)
    q1.metric("Awaiting review", len(queue))
    n_rev = db().execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    q2.metric("Reviews recorded", n_rev)
    n_al = db().execute("SELECT COUNT(*) FROM reviews WHERE action IN ('correct','flag')").fetchone()[0]
    q3.metric("Active-learning queue", n_al)
    if len(queue) == 0:
        st.markdown('<div class="note">No low-confidence detections at the current assessment visit. '
                    'Raise the confidence filter or move the timeline to explore the review path.</div>', unsafe_allow_html=True)
    for _, r in queue.iterrows():
        tr = next(t for t in bundle["tracks"] if t["cid"] == r["Crack"])
        comp = bundle["visits"][asof]["comps"][tr["comps"][asof]]
        cx, cy = comp["centroid"]; rad = 46
        x0, x1 = int(clamp(cx - rad, 0, W - 2 * rad)), int(clamp(cx + rad, 2 * rad, W))
        y0, y1 = int(clamp(cy - rad, 0, H - 2 * rad)), int(clamp(cy + rad, 2 * rad, H))
        crop = compose_overlay(bundle, asof, dict(mask=True, skel=True, heat=False, labels=False,
                                                  defects=False, targets=False), 0, 0, gsv, False)[y0:y1, x0:x1]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 1.6, 1.6])
            c1.image(crop)
            with c2:
                st.markdown(f"**{r['Crack']} · {r['Element']}**")
                st.markdown(chip(f"conf {r['Conf']:.2f}", "amber") + " " +
                            chip(f"{r['Width mm']:.3f} ±{r['±σ']:.3f} mm", "cyan") + " " +
                            chip(r["Band"], "red" if r["Band"] in ("CRITICAL", "HIGH") else ""), unsafe_allow_html=True)
                st.caption("Suggested action: verify width against the 10 mm scale bar; "
                           "hairline near GSD limit — accept, flag, or correct.")
            with c3:
                a1, a2 = st.columns(2)
                if a1.button("✓ Accept", key=f"acc_{r['Crack']}", **W_BTN):
                    add_review(site_key, r["Crack"], "accept", r["Width mm"], r["Width mm"], "verified at scale bar")
                    st.toast(f"{r['Crack']} accepted — logged to audit")
                    st.rerun()
                if a2.button("⚑ Flag", key=f"flag_{r['Crack']}", **W_BTN):
                    add_review(site_key, r["Crack"], "flag", r["Width mm"], r["Width mm"], "needs engineer re-inspection")
                    st.toast(f"{r['Crack']} flagged for engineer review")
                    st.rerun()
                with st.expander("✎ Correct width"):
                    new_w = st.number_input("Verified width (mm)", 0.05, 2.0, float(r["Width mm"]),
                                            0.01, format="%.2f", key=f"nw_{r['Crack']}")
                    if st.button("Submit correction", key=f"sub_{r['Crack']}", type="primary", **W_BTN):
                        add_review(site_key, r["Crack"], "correct", r["Width mm"], new_w, "manual caliper correction")
                        st.toast(f"{r['Crack']} corrected → active-learning queue")
                        st.rerun()
    sec("Audit & active learning", "SQLite persistence · 500-event retention · export for CVAT")
    a1, a2 = st.columns([1.6, 1])
    with a1:
        aud = pd.read_sql_query("SELECT ts, event, detail FROM audit ORDER BY id DESC LIMIT 15", db())
        st.dataframe(aud, hide_index=True, **W_DF)
    with a2:
        revs = pd.read_sql_query("SELECT ts, site, crack_id, action, old_mm, new_mm, reviewer FROM reviews ORDER BY id DESC LIMIT 12", db())
        st.dataframe(revs, hide_index=True, **W_DF)
        al = pd.read_sql_query("SELECT * FROM reviews WHERE action IN ('correct','flag')", db()).to_dict("records")
        st.download_button("⬇ Active-learning export (CVAT-style JSON)",
                           json.dumps({"version": "cracktrack-al-1.0", "samples": al}, indent=2).encode(),
                           file_name="cracktrack_active_learning.json", mime="application/json",
                           on_click=log_event, args=("export.active_learning", f"{len(al)} samples"), **W_DL)
    st.markdown('<div class="note warn">Governance: decision-support only until prospective validation with '
                'engineer sign-off. People in real imagery must be blurred/silhouetted; retention limits, '
                'consent signage and GDPR/local video law apply. Synthetic outputs are watermarked. '
                'Access is audited; model artefacts are signed in production.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ footer --
st.markdown(f"""
<div class="footer">
  {chip('CrackTrack · CV-09', 'amber')}
  <span>run hash <b class="mono">{bundle['hash']}</b></span>
  <span>seed <b class="mono">{st.session_state.seed}</b></span>
  <span>scale <b class="mono">{st.session_state.scale}</b></span>
  <span>content-hashed, reproducible pipeline · SQLite audit</span>
  <span style="margin-left:auto">⚠ synthetic demo data · decision-support only · not a certified assessment</span>
</div>""", unsafe_allow_html=True)