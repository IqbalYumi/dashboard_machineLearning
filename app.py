import json
import re
from collections import Counter
from pathlib import Path

import traceback
from unittest.mock import patch

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

# ==========================================
# KONFIGURASI HALAMAN & PATH
# ==========================================
st.set_page_config(
    page_title="Baca Ulasan Hotel",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEVICE = torch.device("cpu")
BASE_DIR = Path(__file__).resolve().parent
SAVED_DIR = BASE_DIR / "saved_models"
DATASET_PATH = BASE_DIR / "dataset_final.csv"

DT_PATH = SAVED_DIR / "model_dt_terbaik.joblib"
BILSTM_PATH = SAVED_DIR / "model_bilstm_terbaik.pt"
LORA_DIR = SAVED_DIR / "adapter_indobert_lora"
HEADS_PATH = LORA_DIR / "heads_7aspek.pt"

DEFAULT_ASPECTS = ["kamar", "kebersihan", "layanan", "makanan", "fasilitas", "lokasi", "harga"]
DEFAULT_LABELS = ["none", "positif", "netral", "negatif"]

# Terjemahan label agar ramah untuk orang awam
LABEL_AWAM = {
    "positif": "Dipuji",
    "netral": "Biasa saja",
    "negatif": "Dikeluhkan",
    "none": "Tidak dibahas",
}
DOMAIN_AWAM = ["Dipuji", "Biasa saja", "Dikeluhkan", "Tidak dibahas"]
ORDER_AWAM = {"Dipuji": 1, "Biasa saja": 2, "Dikeluhkan": 3, "Tidak dibahas": 4}

KATA_KUNCI_ASPEK = {
    "kamar": ["kamar", "kasur", "bantal", "ac", "air panas", "kran", "tv", "lampu", "pintu", "luas", "sempit", "empuk"],
    "kebersihan": ["kebersihan", "bersih", "kotor", "bau", "rapi", "noda", "sampah", "serangga", "higienis", "berdebu", "apek"],
    "layanan": ["layanan", "pelayanan", "staf", "staff", "resepsionis", "petugas", "ramah", "lambat", "sopan", "antri", "check in"],
    "makanan": ["makanan", "sarapan", "breakfast", "menu", "restoran", "resto", "minuman", "enak", "lezat", "hambar"],
    "fasilitas": ["fasilitas", "kolam", "gym", "spa", "wifi", "parkir", "lift", "lobi", "ballroom", "suasana", "nyaman"],
    "lokasi": ["lokasi", "letak", "akses", "jarak", "strategis", "dekat", "macet", "jalan", "mall", "pusat kota"],
    "harga": ["harga", "tarif", "biaya", "mahal", "murah", "worth it", "terjangkau", "sebanding"],
}

SARAN_OPERASIONAL = {
    "kamar": "Periksa kondisi AC, air panas, lampu, dan kenyamanan kasur sebelum kamar dipakai tamu.",
    "kebersihan": "Perketat pengecekan kamar mandi, saluran air, sprei, dan sirkulasi udara agar bebas bau atau debu.",
    "layanan": "Percepat proses check-in/check-out saat jam ramai dan samakan standar keramahan petugas resepsionis.",
    "makanan": "Pastikan menu sarapan selalu hangat, bervariasi, dan cepat diisi ulang saat ramai.",
    "fasilitas": "Rutin rawat koneksi Wi-Fi, area parkir, lift, serta kebersihan kolam dan lobi.",
    "lokasi": "Berikan petunjuk arah atau rute alternatif kepada tamu jika jalan depan sering macet.",
    "harga": "Jelaskan dengan transparan fasilitas yang sudah termasuk dalam harga agar tamu merasa sepadan.",
}

SARAN_TAMU = {
    "kamar": "Lihat foto terbaru kamar dan cek komentar tamu lain soal ukuran serta suhu AC.",
    "kebersihan": "Utamakan membaca ulasan terbaru tentang kondisi kamar mandi dan aroma ruangan.",
    "layanan": "Perhatikan catatan kecepatan check-in jika kamu berencana datang saat jam sibuk atau akhir pekan.",
    "makanan": "Jika paket sudah termasuk sarapan, cek kecocokan variasi menunya terlebih dahulu.",
    "fasilitas": "Tanyakan langsung ke hotel soal ketersediaan parkir atau kekuatan Wi-Fi jika dibutuhkan.",
    "lokasi": "Cek perkiraan waktu tempuh saat jam kerja ke lokasi tujuan utamamu.",
    "harga": "Bandingkan total biaya akhir (termasuk pajak dan sarapan) dengan hotel sekelas di sekitarnya.",
}

# Palet Warna Natural Flat (Tanpa Gradasi)
WARNA_INK = "#1C1917"
WARNA_SUB = "#57534E"
WARNA_GRID = "#EBE7DF"

WARNA_SENTIMEN = {
    "Dipuji": "#3D6B59",
    "Biasa saja": "#9E7835",
    "Dikeluhkan": "#A64B42",
    "Tidak dibahas": "#CFCAC0",
}

WARNA_MODEL = {
    "Pemeriksa Utama (IndoBERT)": "#2F3E46",
    "Pemeriksa Kalimat (BiLSTM)": "#B58B61",
}


def to_awam(label: str) -> str:
    return LABEL_AWAM.get(str(label).strip().lower(), "Tidak dibahas")


# ==========================================
# CUSTOM CSS: RAMAH, KONTRAS TINGGI, FLAT
# ==========================================
def inject_editorial_ui_css():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

:root, html, body, .stApp {
  color-scheme: light !important;
  font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  color: #1C1917 !important;
}

.stApp,
[data-testid="stAppViewContainer"] {
  background-color: #F6F4EF !important;
  color: #1C1917 !important;
}

/* Hilangkan bar hitam gelap di bagian atas */
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
  background-color: #F6F4EF !important;
  color: #1C1917 !important;
}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {
  color: #44403C !important;
  fill: #44403C !important;
}

section[data-testid="stMain"] .block-container {
  max-width: 1080px;
  padding-top: 3.6rem !important;
  padding-bottom: 4rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: #EFECE5 !important;
  border-right: 1px solid #DDD8CE !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: #292524 !important;
}

section[data-testid="stSidebar"] .block-container {
  padding-top: 2rem;
  padding-left: 1.15rem;
  padding-right: 1.15rem;
}

.brand-mark {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.7rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #78716C;
  margin-bottom: 0.25rem;
}

.brand-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.42rem;
  font-weight: 600;
  color: #1C1917;
  line-height: 1.2;
  margin-bottom: 0.25rem;
}

.brand-sub {
  font-size: 0.8rem;
  color: #57534E;
  line-height: 1.45;
  margin-bottom: 1.25rem;
}

.nav-section-label {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #78716C;
  margin: 0.9rem 0 0.45rem 0;
}

/* Tombol Navbar Sidebar */
section[data-testid="stSidebar"] .stButton > button {
  width: 100% !important;
  display: flex !important;
  justify-content: flex-start !important;
  align-items: center !important;
  text-align: left !important;
  padding: 0.64rem 0.85rem !important;
  margin-bottom: 0.18rem !important;
  border-radius: 6px !important;
  border: 1px solid transparent !important;
  border-left: 3px solid transparent !important;
  background-color: transparent !important;
  color: #44403C !important;
  font-size: 0.9rem !important;
  font-weight: 500 !important;
  box-shadow: none !important;
  transition: background-color 0.15s ease, color 0.15s ease !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
  background-color: #E4E0D7 !important;
  color: #1C1917 !important;
  border-color: transparent !important;
  border-left: 3px solid #A8A29E !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
  background-color: #FFFFFF !important;
  color: #1C1917 !important;
  border: 1px solid #DDD8CE !important;
  border-left: 3px solid #2F3E46 !important;
  font-weight: 600 !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover {
  background-color: #FFFFFF !important;
  color: #1C1917 !important;
  border: 1px solid #CFCAC0 !important;
  border-left: 3px solid #2F3E46 !important;
}

section[data-testid="stSidebar"] .stButton > button p {
  color: inherit !important;
  margin: 0 !important;
  text-align: left !important;
  font-size: 0.9rem !important;
}

.sidebar-divider {
  border-top: 1px solid #DDD8CE;
  margin: 1.15rem 0;
}

.ready-box {
  background-color: #FFFFFF;
  border: 1px solid #E2DDD3;
  border-radius: 6px;
  padding: 0.85rem 0.95rem;
  margin-bottom: 0.75rem;
}

.ready-head {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.84rem;
  font-weight: 600;
  color: #1C1917;
  margin-bottom: 0.25rem;
}

.ready-desc {
  font-size: 0.78rem;
  color: #57534E;
  line-height: 1.45;
}

.dot-ok {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background-color: #3D6B59;
  display: inline-block;
  flex-shrink: 0;
}

.dot-off {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background-color: #A64B42;
  display: inline-block;
  flex-shrink: 0;
}

.status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.77rem;
  color: #44403C;
  padding: 0.22rem 0;
}

.status-tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.67rem;
  color: #78716C;
}

/* Header Halaman Utama */
.page-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 2.15rem;
  font-weight: 600;
  color: #1C1917;
  line-height: 1.15;
  letter-spacing: -0.015em;
  margin: 0 0 0.45rem 0;
}

.page-desc {
  font-size: 0.96rem;
  color: #44403C;
  max-width: 66ch;
  line-height: 1.6;
  margin: 0 0 1.25rem 0;
}

/* Panduan 3 Langkah */
.step-strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.75rem;
  background-color: #EFECE5;
  border: 1px solid #E2DDD3;
  border-radius: 6px;
  padding: 0.85rem 1.05rem;
  margin-bottom: 1.35rem;
}

.step-item {
  display: flex;
  align-items: flex-start;
  gap: 0.6rem;
}

.step-num {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  font-weight: 500;
  color: #FFFFFF;
  background-color: #2F3E46;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 0.08rem;
}

.step-text strong {
  display: block;
  font-size: 0.84rem;
  color: #1C1917;
  font-weight: 600;
  margin-bottom: 0.08rem;
}

.step-text span {
  display: block;
  font-size: 0.78rem;
  color: #57534E;
  line-height: 1.35;
}

.field-label {
  font-size: 0.88rem;
  font-weight: 600;
  color: #1C1917;
  margin: 0.1rem 0 0.4rem 0;
}

.field-hint {
  font-size: 0.8rem;
  color: #57534E;
  margin-top: 0.15rem;
}

/* Kartu Input Pembungkus Halus */
.preview-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.85rem;
  margin-top: 1.4rem;
}

.preview-card {
  background-color: #FFFFFF;
  border: 1px solid #E3DFD6;
  border-radius: 6px;
  padding: 1rem 1.15rem;
}

.preview-title {
  font-size: 0.9rem;
  font-weight: 600;
  color: #1C1917;
  margin-bottom: 0.25rem;
}

.preview-desc {
  font-size: 0.82rem;
  color: #57534E;
  line-height: 1.48;
}

.rule-line {
  border-top: 1px solid #DDD8CE;
  margin: 1.35rem 0 1.4rem 0;
}

/* KPI Strip */
.metric-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  border-top: 1px solid #1C1917;
  border-bottom: 1px solid #DDD8CE;
  margin: 1.25rem 0 1.6rem 0;
}

.metric-cell {
  padding: 1rem 1.05rem 1rem 0.25rem;
  border-right: 1px solid #DDD8CE;
}

.metric-cell:not(:first-child) {
  padding-left: 1.05rem;
}

.metric-cell:last-child {
  border-right: none;
}

.metric-label {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #78716C;
  margin-bottom: 0.35rem;
}

.metric-value {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.6rem;
  font-weight: 600;
  color: #1C1917;
  line-height: 1.12;
  margin-bottom: 0.2rem;
}

.metric-note {
  font-size: 0.78rem;
  color: #57534E;
}

/* Judul & Bingkai Grafik */
.section-head {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.22rem;
  font-weight: 600;
  color: #1C1917;
  margin: 0.15rem 0 0.15rem 0;
}

.section-sub {
  font-size: 0.83rem;
  color: #57534E;
  margin: 0 0 0.8rem 0;
  line-height: 1.48;
}

.chart-frame {
  background-color: #FFFFFF;
  border: 1px solid #E3DFD6;
  border-radius: 6px;
  padding: 1.15rem 1.25rem 0.9rem 1.25rem;
  margin-bottom: 1.15rem;
}

/* Kotak Saran & Kartu Hotel */
.note-box {
  background-color: #FFFFFF;
  border: 1px solid #E3DFD6;
  border-top: 2.5px solid #2F3E46;
  border-radius: 4px;
  padding: 1.1rem 1.25rem;
  margin-bottom: 0.9rem;
}

.note-box.warn {
  border-top-color: #A64B42;
}

.note-box.ok {
  border-top-color: #3D6B59;
}

.note-kicker {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.69rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #57534E;
  margin-bottom: 0.45rem;
}

.note-list {
  margin: 0.25rem 0 0 0;
  padding-left: 1.1rem;
  font-size: 0.88rem;
  color: #292524;
  line-height: 1.55;
}

.note-list li {
  margin-bottom: 0.42rem;
}

.hotel-card {
  background-color: #FFFFFF;
  border: 1px solid #E3DFD6;
  border-radius: 6px;
  padding: 1.1rem 1.3rem;
  margin-bottom: 0.8rem;
}

.hotel-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 1rem;
  border-bottom: 1px solid #F0EDE6;
  padding-bottom: 0.55rem;
  margin-bottom: 0.65rem;
}

.hotel-rank {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.75rem;
  color: #78716C;
  margin-right: 0.55rem;
}

.hotel-name {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.25rem;
  font-weight: 600;
  color: #1C1917;
}

.hotel-score {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.9rem;
  font-weight: 500;
  color: #2F3E46;
}

.bar-track {
  width: 100%;
  height: 5px;
  background-color: #EEEAE2;
  border-radius: 2px;
  overflow: hidden;
  margin: 0.35rem 0 0.7rem 0;
}

.bar-fill {
  height: 100%;
  background-color: #3D6B59;
}

.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin-top: 0.45rem;
}

.tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.71rem;
  padding: 0.18rem 0.52rem;
  border-radius: 3px;
  border: 1px solid #E3DFD6;
  background-color: #F6F4EF;
  color: #44403C;
}

.tag-positif {
  background-color: #EDF3F0;
  border-color: #C7DCD2;
  color: #2E5445;
}

.tag-negatif {
  background-color: #F7ECEA;
  border-color: #E6C7C2;
  color: #873A32;
}

.tag-netral {
  background-color: #F7F2E6;
  border-color: #E5D6B5;
  color: #7A5C24;
}

/* Tabel Perbandingan */
.ed-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.87rem;
}

.ed-table th {
  font-family: 'IBM Plex Mono', monospace;
  text-align: left;
  font-size: 0.69rem;
  font-weight: 500;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #57534E;
  padding: 0.62rem 0.65rem;
  border-bottom: 1px solid #1C1917;
}

.ed-table td {
  padding: 0.65rem 0.65rem;
  border-bottom: 1px solid #ECE8E0;
  color: #292524;
}

.ed-table tr:last-child td {
  border-bottom: none;
}

/* Badge Label */
.badge {
  display: inline-block;
  padding: 0.18rem 0.55rem;
  border-radius: 3px;
  font-size: 0.75rem;
  font-weight: 500;
  white-space: nowrap;
}

.badge-positif {
  background-color: #EDF3F0;
  color: #2E5445;
  border: 1px solid #C7DCD2;
}

.badge-negatif {
  background-color: #F7ECEA;
  color: #873A32;
  border: 1px solid #E6C7C2;
}

.badge-netral {
  background-color: #F7F2E6;
  color: #7A5C24;
  border: 1px solid #E5D6B5;
}

.badge-none {
  background-color: #F1EFEA;
  color: #6B655D;
  border: 1px solid #E3DFD6;
}

/* Tombol Halaman Utama */
section[data-testid="stMain"] .stButton > button {
  border-radius: 6px !important;
  border: 1px solid #CFCAC0 !important;
  background-color: #FFFFFF !important;
  color: #1C1917 !important;
  font-size: 0.84rem !important;
  font-weight: 500 !important;
  padding: 0.48rem 0.9rem !important;
  box-shadow: none !important;
  transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

section[data-testid="stMain"] .stButton > button p {
  color: inherit !important;
  margin: 0 !important;
}

section[data-testid="stMain"] .stButton > button:hover {
  background-color: #EFECE5 !important;
  border-color: #A8A29E !important;
  color: #1C1917 !important;
}

section[data-testid="stMain"] .stButton > button[kind="primary"],
section[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"] {
  background-color: #2F3E46 !important;
  border-color: #2F3E46 !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  padding: 0.6rem 1.4rem !important;
}

section[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
section[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"]:hover {
  background-color: #1F2B31 !important;
  border-color: #1F2B31 !important;
  color: #FFFFFF !important;
}

/* Textarea Kontras Tinggi */
section[data-testid="stMain"] .stTextArea textarea {
  background-color: #FFFFFF !important;
  border: 1px solid #BDB7AC !important;
  border-radius: 6px !important;
  color: #1C1917 !important;
  caret-color: #1C1917 !important;
  font-size: 0.96rem !important;
  line-height: 1.58 !important;
  padding: 0.95rem 1.05rem !important;
  box-shadow: none !important;
}

section[data-testid="stMain"] .stTextArea textarea::placeholder {
  color: #78716C !important;
  opacity: 1 !important;
}

section[data-testid="stMain"] .stTextArea textarea:focus {
  border-color: #2F3E46 !important;
  box-shadow: 0 0 0 2px rgba(47, 62, 70, 0.14) !important;
}

/* Expander bersih */
[data-testid="stExpander"] {
  background-color: #FFFFFF !important;
  border: 1px solid #E2DDD3 !important;
  border-radius: 6px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
  color: #292524 !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
}

/* Responsive mobile */
@media (max-width: 768px) {
  .step-strip, .preview-grid, .metric-strip {
    grid-template-columns: 1fr;
  }
  .metric-cell {
    border-right: none;
    border-bottom: 1px solid #DDD8CE;
    padding: 0.75rem 0.25rem !important;
  }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent", font="IBM Plex Sans")
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=WARNA_GRID,
            domainColor="#CFCAC0",
            tickColor="#CFCAC0",
            labelColor=WARNA_SUB,
            titleColor=WARNA_SUB,
            labelFontSize=11,
            titleFontSize=11,
            titlePadding=8,
        )
        .configure_legend(
            labelColor=WARNA_INK,
            titleColor=WARNA_SUB,
            labelFontSize=11,
            symbolSize=95,
            padding=4,
        )
    )


def badge_html(label: str) -> str:
    clean = str(label).strip().lower()
    cls = clean if clean in {"positif", "negatif", "netral", "none"} else "none"
    return f'<span class="badge badge-{cls}">{to_awam(clean)}</span>'


def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col_low, col_orig in lower_map.items():
        if any(cand in col_low for cand in candidates):
            return col_orig
    return None


# ==========================================
# ARSITEKTUR MODEL BiLSTM
# ==========================================
class MultiAspectBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_aspects: int = 7,
        num_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.aspect_attn = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, 1) for _ in range(num_aspects)]
        )
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim * 4, num_classes) for _ in range(num_aspects)]
        )

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.emb_drop(self.embedding(input_ids))
        lstm_out, _ = self.bilstm(emb)
        mask_exp = mask.unsqueeze(-1)
        mean_pool = (lstm_out * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)

        logits_list = []
        for i in range(len(self.heads)):
            attn_scores = self.aspect_attn[i](lstm_out).squeeze(-1).masked_fill(mask == 0, -1e9)
            attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
            attn_pool = torch.sum(lstm_out * attn_weights, dim=1)
            feat = self.dropout(torch.cat([attn_pool, mean_pool], dim=1))
            logits_list.append(self.heads[i](feat))
        return torch.stack(logits_list, dim=1)


def tokenisasi_sederhana(teks: str) -> list[str]:
    return re.findall(r"\b\w+\b", str(teks).lower())


# ==========================================
# LOAD MODEL & DATASET (CACHED)
# ==========================================
@st.cache_resource(show_spinner="Menyiapkan sistem pembaca ulasan...")
def load_all_models():
    dt_model = joblib.load(DT_PATH)

    bilstm_ckpt = torch.load(BILSTM_PATH, map_location=DEVICE, weights_only=False)
    bilstm_sd = bilstm_ckpt["model_state_dict"]
    vocab_kata = bilstm_ckpt["vocab_kata"]
    max_len_bilstm = int(bilstm_ckpt["max_len"])
    aspects = list(bilstm_ckpt.get("aspects", DEFAULT_ASPECTS))
    labels = list(bilstm_ckpt.get("labels", DEFAULT_LABELS))

    vocab_size, embed_dim = bilstm_sd["embedding.weight"].shape
    num_classes, hidden_quad = bilstm_sd["heads.0.weight"].shape
    hidden_dim = hidden_quad // 4

    bilstm_model = MultiAspectBiLSTM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_aspects=len(aspects),
        num_classes=num_classes,
    )
    bilstm_model.load_state_dict(bilstm_sd)
    bilstm_model.to(DEVICE).eval()

    with open(LORA_DIR / "adapter_config.json", "r", encoding="utf-8") as f:
        adapter_cfg = json.load(f)
    base_model_name = adapter_cfg.get("base_model_name_or_path", "indobenchmark/indobert-base-p1")

    tok_source = str(LORA_DIR) if (LORA_DIR / "tokenizer_config.json").exists() else base_model_name
    tokenizer = AutoTokenizer.from_pretrained(tok_source)

    _orig_torch_load = torch.load

    def _torch_load_legacy(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    # Sementara izinkan format non-zipfile untuk checkpoint tepercaya (IndoBERT & LoRA)
    with patch("torch.load", _torch_load_legacy):
        base_encoder = AutoModel.from_pretrained(base_model_name)
        bert_lora = PeftModel.from_pretrained(base_encoder, str(LORA_DIR))
    bert_lora.to(DEVICE).eval()

    heads_sd = torch.load(HEADS_PATH, map_location=DEVICE, weights_only=False)
    bert_num_classes, bert_in_features = heads_sd["0.weight"].shape
    num_heads = len([k for k in heads_sd.keys() if k.endswith(".weight")])

    bert_heads = nn.ModuleList(
        [nn.Linear(bert_in_features, bert_num_classes) for _ in range(num_heads)]
    )
    bert_heads.load_state_dict(heads_sd)
    bert_heads.to(DEVICE).eval()

    meta = {
        "aspects": aspects,
        "labels": labels,
        "id2label": {i: lbl for i, lbl in enumerate(labels)},
        "vocab_kata": vocab_kata,
        "max_len_bilstm": max_len_bilstm,
        "aug_bilstm": bilstm_ckpt.get("augmentasi", "-"),
        "base_bert": base_model_name,
        "bert_in_features": bert_in_features,
    }
    return dt_model, bilstm_model, (tokenizer, bert_lora, bert_heads), meta

@st.cache_data(show_spinner=False)
def load_dataset(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for col in df.columns:
        if col.lower().strip() in DEFAULT_ASPECTS:
            df[col] = df[col].astype(str).str.strip().str.lower()
    return df


# ==========================================
# FUNGSI INFERENSI
# ==========================================
def _extract_clf_and_vec(obj):
    clf = obj if hasattr(obj, "predict") else None
    vec = obj if (hasattr(obj, "transform") and not hasattr(obj, "predict")) else None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if hasattr(item, "predict") and clf is None:
                clf = item
            elif hasattr(item, "transform") and not hasattr(item, "predict") and vec is None:
                vec = item
    return clf, vec


def _decode_label(val, dt_labels: list[str]) -> str:
    if isinstance(val, (int, np.integer)) and 0 <= int(val) < len(dt_labels):
        return dt_labels[int(val)]
    return str(val)


def predict_dt(dt_model, teks: str, aspects: list[str], labels: list[str]) -> list[str]:
    clf, vectorizer = _extract_clf_and_vec(dt_model)
    dt_labels = labels
    aspect_models = None

    if isinstance(dt_model, dict):
        if "labels" in dt_model:
            dt_labels = list(dt_model["labels"])
        if all(asp in dt_model for asp in aspects):
            aspect_models = dt_model
        for v in dt_model.values():
            sub_clf, sub_vec = _extract_clf_and_vec(v)
            if sub_vec is not None and vectorizer is None:
                vectorizer = sub_vec
            if sub_clf is not None and clf is None:
                clf = sub_clf
            if isinstance(v, dict) and all(asp in v for asp in aspects):
                aspect_models = v

    if aspect_models is not None:
        hasil = []
        for asp in aspects:
            asp_clf, asp_vec = _extract_clf_and_vec(aspect_models[asp])
            vec_aktif = asp_vec if asp_vec is not None else vectorizer
            X_asp = vec_aktif.transform([teks]) if vec_aktif is not None else [teks]
            val = np.array(asp_clf.predict(X_asp)).ravel()[0]
            hasil.append(_decode_label(val, dt_labels))
        return hasil

    X_input = vectorizer.transform([teks]) if vectorizer is not None else [teks]
    raw_pred = np.array(clf.predict(X_input))

    if raw_pred.ndim == 2 and raw_pred.shape[1] == len(aspects):
        return [_decode_label(val, dt_labels) for val in raw_pred[0]]

    lbl = _decode_label(raw_pred.ravel()[0], dt_labels)
    return [lbl] * len(aspects)


def _encode_teks_lstm(teks: str, vocab: dict, max_len: int):
    tokens = tokenisasi_sederhana(teks)[:max_len]
    ids = [vocab.get(t, 1) for t in tokens]
    if not ids:
        ids = [1]
    mask = [1] * len(ids)
    pad_len = max_len - len(ids)
    return (
        torch.tensor([ids + [0] * pad_len], dtype=torch.long, device=DEVICE),
        torch.tensor([mask + [0] * pad_len], dtype=torch.float32, device=DEVICE),
    )


def predict_bilstm_kalimat(bilstm_model, teks: str, meta: dict, gunakan_fokus_klausa: bool = True):
    aspects = meta["aspects"]
    id2label = meta["id2label"]
    vocab = meta["vocab_kata"]
    max_len = meta["max_len_bilstm"]

    ids_f, msk_f = _encode_teks_lstm(teks, vocab, max_len)
    with torch.no_grad():
        logits_f = bilstm_model(ids_f, msk_f)
        probs = torch.softmax(logits_f, dim=-1).squeeze(0).cpu().numpy()
        preds_f = np.argmax(probs, axis=-1)

    hasil = {asp: id2label[int(p)] for asp, p in zip(aspects, preds_f)}

    if gunakan_fokus_klausa:
        klausa_list = [
            k.strip()
            for k in re.split(r",|\btapi\b|\bnamun\b|\bdan\b", teks.lower())
            if len(k.strip()) > 3
        ]
        if len(klausa_list) > 1:
            for idx_asp, asp in enumerate(aspects):
                klausa_rel = []
                for kl in klausa_list:
                    if asp == "kamar" and (
                        "kebersihan kamar" in kl
                        or ("kamar mandi" in kl and any(w in kl for w in ["bau", "kotor", "berdebu", "apek"]))
                    ):
                        continue
                    if any(kw in kl for kw in KATA_KUNCI_ASPEK.get(asp, [])):
                        klausa_rel.append(kl)

                if 0 < len(klausa_rel) < len(klausa_list):
                    teks_fokus = " tapi ".join(klausa_rel) if len(klausa_rel) > 1 else klausa_rel[0]
                    ids_k, msk_k = _encode_teks_lstm(teks_fokus, vocab, max_len)
                    with torch.no_grad():
                        logits_k = bilstm_model(ids_k, msk_k)[:, idx_asp, :]
                        probs_k = torch.softmax(logits_k, dim=-1).squeeze(0).cpu().numpy()
                        pred_k_id = int(np.argmax(probs_k))
                    if id2label[pred_k_id] != "none":
                        hasil[asp] = id2label[pred_k_id]
                        probs[idx_asp] = probs_k

    return [hasil[asp] for asp in aspects], probs


def predict_indobert_lora(bert_bundle, teks: str, meta: dict):
    tokenizer, bert_lora, bert_heads = bert_bundle
    labels = meta["labels"]
    in_features = meta["bert_in_features"]

    enc = tokenizer(
        teks,
        truncation=True,
        max_length=128,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        out = bert_lora(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = out.last_hidden_state
        cls_pool = seq_out[:, 0, :]

        if in_features == cls_pool.shape[-1] * 2:
            mask_exp = attention_mask.unsqueeze(-1).float()
            mean_pool = (seq_out * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)
            feat = torch.cat([cls_pool, mean_pool], dim=-1)
        else:
            feat = cls_pool

        probs_list = []
        for head in bert_heads:
            logits = head(feat)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            probs_list.append(probs)

    probs_arr = np.array(probs_list)
    pred_labels = [labels[int(np.argmax(p))] for p in probs_arr]
    return pred_labels, probs_arr


# ==========================================
# UTILITAS HITUNGAN DATASET
# ==========================================
def compute_aspect_summary(df: pd.DataFrame, aspects: list[str]) -> pd.DataFrame:
    rows = []
    n_total = max(len(df), 1)
    for asp in aspects:
        if asp not in df.columns:
            continue
        vc = df[asp].astype(str).str.strip().str.lower().value_counts()
        pos = int(vc.get("positif", 0))
        net = int(vc.get("netral", 0))
        neg = int(vc.get("negatif", 0))
        non = int(vc.get("none", 0))
        mentioned = pos + net + neg
        denom = max(mentioned, 1)
        rows.append(
            {
                "AspekKey": asp,
                "Aspek": asp.capitalize(),
                "Positif": pos,
                "Netral": net,
                "Negatif": neg,
                "None": non,
                "Terbahas": mentioned,
                "VolumePct": round((mentioned / n_total) * 100, 1),
                "PosRate": round((pos / denom) * 100, 1),
                "NegRate": round((neg / denom) * 100, 1),
                "NSS": round(((pos - neg) / denom) * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def compute_hotel_ranking(
    df: pd.DataFrame,
    hotel_col: str,
    rating_col: str | None,
    aspects: list[str],
    selected_aspects: list[str],
    min_reviews: int,
) -> pd.DataFrame:
    active_aspects = selected_aspects if selected_aspects else aspects
    records = []

    for hotel_name, grp in df.groupby(hotel_col):
        n_rev = len(grp)
        if n_rev < min_reviews:
            continue

        avg_rating = None
        if rating_col is not None:
            r_vals = pd.to_numeric(grp[rating_col], errors="coerce").dropna()
            avg_rating = float(r_vals.mean()) if not r_vals.empty else None

        aspect_scores = {}
        weighted_sum = 0.0
        weight_count = 0

        for asp in aspects:
            if asp not in grp.columns:
                continue
            vc = grp[asp].astype(str).str.strip().str.lower().value_counts()
            pos = int(vc.get("positif", 0))
            net = int(vc.get("netral", 0))
            neg = int(vc.get("negatif", 0))
            ment = pos + net + neg
            score_asp = ((pos + 0.5 * net + 1.0) / (ment + 2.0)) * 100
            aspect_scores[asp] = {
                "score": round(score_asp, 1),
                "pos": pos,
                "neg": neg,
                "net": net,
                "ment": ment,
            }
            if asp in active_aspects:
                weighted_sum += score_asp
                weight_count += 1

        overall = round(weighted_sum / max(weight_count, 1), 1)
        pos_total = sum(v["pos"] for v in aspect_scores.values())
        neg_total = sum(v["neg"] for v in aspect_scores.values())
        net_all = sum(v["pos"] + v["net"] + v["neg"] for v in aspect_scores.values())
        nss_hotel = round(((pos_total - neg_total) / max(net_all, 1)) * 100, 1)

        sorted_asp = sorted(aspect_scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
        keunggulan = [k.capitalize() for k, v in sorted_asp[:2] if v["ment"] > 0]
        perlu_cek = [k.capitalize() for k, v in sorted_asp[-2:] if v["neg"] > 0]

        records.append(
            {
                "Hotel": str(hotel_name),
                "Ulasan": n_rev,
                "Skor": overall,
                "NSS": nss_hotel,
                "Rating": round(avg_rating, 2) if avg_rating is not None else None,
                "Keunggulan": keunggulan,
                "PerluCek": perlu_cek,
                "Detail": aspect_scores,
            }
        )

    res = pd.DataFrame(records)
    if not res.empty:
        res = res.sort_values(["Skor", "Ulasan"], ascending=[False, False]).reset_index(drop=True)
    return res


# ==========================================
# INISIALISASI APLIKASI & SIDEBAR NAVBAR
# ==========================================
inject_editorial_ui_css()

try:
    dt_model, bilstm_model, bert_bundle, meta = load_all_models()
    model_ok = True
    model_err = ""
except Exception as e:
    model_ok = False
    model_err = str(e)
    meta = {
        "aspects": DEFAULT_ASPECTS,
        "labels": DEFAULT_LABELS,
        "id2label": {i: l for i, l in enumerate(DEFAULT_LABELS)},
        "aug_bilstm": "-",
    }

df_raw = load_dataset(str(DATASET_PATH))
dataset_ok = df_raw is not None and not df_raw.empty

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Baca Ulasan"
if "teks_ulasan" not in st.session_state:
    st.session_state.teks_ulasan = ""
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None


def set_page(page_name: str):
    st.session_state.nav_page = page_name


def set_contoh(teks: str):
    st.session_state.teks_ulasan = teks


with st.sidebar:
    st.markdown(
        '<div class="brand-mark">Panduan Ulasan</div>'
        '<div class="brand-title">Cek Kualitas Hotel</div>'
        '<div class="brand-sub">Ubah ulasan tamu menjadi ringkasan pujian, keluhan, dan saran praktis.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nav-section-label">Menu</div>', unsafe_allow_html=True)
    for page_name in ["Baca Ulasan", "Ringkasan Data", "Saran Hotel"]:
        is_active = st.session_state.nav_page == page_name
        st.button(
            page_name,
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=set_page,
            args=(page_name,),
        )

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    dot_m = "dot-ok" if model_ok else "dot-off"
    status_judul = "Aplikasi siap digunakan" if model_ok else "Ada kendala sistem"
    info_data = f"{len(df_raw):,} ulasan tersimpan".replace(",", ".") if dataset_ok else "File ulasan belum ada"
    st.markdown(
        f'<div class="ready-box">'
        f'<div class="ready-head"><span class="{dot_m}"></span>{status_judul}</div>'
        f'<div class="ready-desc">3 pemeriksa aktif · {info_data}.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Pengaturan & info teknis"):
        fokus_klausa = st.toggle(
            "Baca kalimat campuran lebih teliti",
            value=True,
            help="Memisahkan kalimat yang memakai kata 'tapi', 'namun', 'dan', atau koma agar pujian dan keluhan tidak saling menutupi.",
        )
        dot_d = "dot-ok" if dataset_ok else "dot-off"
        jml_data_txt = f"{len(df_raw):,} brs".replace(",", ".") if dataset_ok else "kosong"
        st.markdown(
            f'<div class="status-row"><span><span class="{dot_m}"></span>&nbsp;Decision Tree</span><span class="status-tag">joblib</span></div>'
            f'<div class="status-row"><span><span class="{dot_m}"></span>&nbsp;BiLSTM</span><span class="status-tag">{meta["aug_bilstm"]}</span></div>'
            f'<div class="status-row"><span><span class="{dot_m}"></span>&nbsp;IndoBERT + LoRA</span><span class="status-tag">7 heads</span></div>'
            f'<div class="status-row"><span><span class="{dot_d}"></span>&nbsp;dataset_final.csv</span><span class="status-tag">{jml_data_txt}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div style="margin-top:1.1rem; font-size:0.74rem; color:#78716C; line-height:1.45;">'
        '7 bagian hotel yang dicek:<br>Kamar, Kebersihan, Layanan, Makanan, Fasilitas, Lokasi, dan Harga.'
        '</div>',
        unsafe_allow_html=True,
    )

nav_page = st.session_state.nav_page

if not model_ok and nav_page == "Baca Ulasan":
    st.error(f"Gagal memuat model: {model_err}")
    st.stop()


# ==========================================
# HALAMAN 1: BACA ULASAN
# ==========================================
if nav_page == "Baca Ulasan":
    st.markdown(
        '<h1 class="page-title">Pahami Isi Ulasan Hotel</h1>'
        '<p class="page-desc">Masukkan satu ulasan tamu di bawah ini. Sistem akan menandai bagian mana yang '
        'dipuji, mana yang biasa saja, mana yang dikeluhkan, serta memberi saran praktis yang mudah ditindaklanjuti.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="step-strip">'
        '<div class="step-item"><div class="step-num">1</div><div class="step-text"><strong>Siapkan ulasan</strong><span>Pilih contoh cepat atau tempel ulasan sendiri.</span></div></div>'
        '<div class="step-item"><div class="step-num">2</div><div class="step-text"><strong>Jalankan pemeriksaan</strong><span>Klik tombol gelap di bawah kotak teks.</span></div></div>'
        '<div class="step-item"><div class="step-num">3</div><div class="step-text"><strong>Baca ringkasan</strong><span>Lihat bagian yang dipuji, dikeluhkan, dan saran.</span></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="field-label">Coba cepat dengan contoh ulasan:</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button(
            "Ada pujian & keluhan",
            use_container_width=True,
            on_click=set_contoh,
            args=("kamarnya luas dan kasur empuk, tapi sayang kamar mandi agak bau dan staf resepsionis lambat",),
        )
    with c2:
        st.button(
            "Lokasi bagus, jalan macet",
            use_container_width=True,
            on_click=set_contoh,
            args=("lokasi hotel sebenarnya strategis dekat mall, tapi akses jalan depan sering macet",),
        )
    with c3:
        st.button(
            "Layanan & sarapan baik",
            use_container_width=True,
            on_click=set_contoh,
            args=("pelayanan staf ramah sekali, kebersihan kamar standar saja cukup bersih, dan sarapan enak",),
        )
    with c4:
        st.button(
            "Bersihkan teks",
            use_container_width=True,
            on_click=set_contoh,
            args=("",),
        )

    st.markdown('<div class="field-label" style="margin-top:0.85rem;">Teks ulasan tamu:</div>', unsafe_allow_html=True)
    teks_input = st.text_area(
        "Teks ulasan tamu",
        key="teks_ulasan",
        height=120,
        label_visibility="collapsed",
        placeholder="Contoh: Kamar bersih dan kasur nyaman, tapi parkirnya sempit dan AC kurang dingin...",
    )

    col_run, col_hint = st.columns([1.45, 3.55])
    with col_run:
        jalankan = st.button("Lihat Hasil Analisis", type="primary", use_container_width=True)
    with col_hint:
        st.markdown(
            '<div class="field-hint" style="padding-top:0.65rem;">'
            'Otomatis mengecek 7 bagian hotel dengan 3 metode pemeriksaan sekaligus.</div>',
            unsafe_allow_html=True,
        )

    if jalankan:
        if not teks_input.strip():
            st.warning("Silakan tulis ulasan atau pilih salah satu tombol contoh di atas terlebih dahulu.")
        else:
            with st.spinner("Sedang membaca isi ulasan pada 7 bagian hotel..."):
                pred_dt = predict_dt(dt_model, teks_input, meta["aspects"], meta["labels"])
                pred_lstm, probs_lstm = predict_bilstm_kalimat(
                    bilstm_model, teks_input, meta, gunakan_fokus_klausa=fokus_klausa
                )
                pred_bert, probs_bert = predict_indobert_lora(bert_bundle, teks_input, meta)
            st.session_state.last_analysis = {
                "teks": teks_input.strip(),
                "pred_dt": pred_dt,
                "pred_lstm": pred_lstm,
                "probs_lstm": probs_lstm,
                "pred_bert": pred_bert,
                "probs_bert": probs_bert,
            }

    hasil = st.session_state.last_analysis
    if hasil is None:
        st.markdown(
            '<div class="preview-grid">'
            '<div class="preview-card"><div class="preview-title">Ringkasan Mudah Dibaca</div>'
            '<div class="preview-desc">Langsung terlihat berapa bagian hotel yang disebut dan apakah kesannya lebih banyak pujian atau keluhan.</div></div>'
            '<div class="preview-card"><div class="preview-title">Bandingkan 3 Pemeriksa</div>'
            '<div class="preview-desc">Lihat apakah ketiga sistem sepakat membaca ulasan, beserta seberapa yakin masing-masing pada tiap bagian.</div></div>'
            '<div class="preview-card"><div class="preview-title">Saran Siap Pakai</div>'
            '<div class="preview-desc">Dapatkan poin perbaikan untuk pengelola hotel sekaligus hal yang perlu dicek calon tamu sebelum memesan.</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        pred_dt = hasil["pred_dt"]
        pred_lstm = hasil["pred_lstm"]
        probs_lstm = hasil["probs_lstm"]
        pred_bert = hasil["pred_bert"]
        probs_bert = hasil["probs_bert"]
        aspects_cap = [a.capitalize() for a in meta["aspects"]]

        aspek_aktif = [p for p in pred_bert if p != "none"]
        jml_aktif = len(aspek_aktif)
        if aspek_aktif:
            top_sent, top_cnt = Counter(aspek_aktif).most_common(1)[0]
            sentimen_utama = to_awam(top_sent)
            ket_sent = f"Muncul di {top_cnt} dari {jml_aktif} bagian yang dibahas"
        else:
            sentimen_utama = "Belum jelas"
            ket_sent = "Tidak ada bagian hotel spesifik yang disebut"

        sepakat = sum(1 for a, b, c in zip(pred_dt, pred_lstm, pred_bert) if a == b == c)
        persen_sepakat = round((sepakat / len(meta["aspects"])) * 100)
        avg_conf_bert = round(float(np.mean(np.max(probs_bert, axis=1))) * 100, 1)

        st.markdown(
            f'<div class="metric-strip">'
            f'<div class="metric-cell"><div class="metric-label">Bagian Disebut</div>'
            f'<div class="metric-value">{jml_aktif} dari {len(meta["aspects"])}</div>'
            f'<div class="metric-note">Dari pembacaan pemeriksa utama</div></div>'
            f'<div class="metric-cell"><div class="metric-label">Kesan Paling Sering</div>'
            f'<div class="metric-value">{sentimen_utama}</div>'
            f'<div class="metric-note">{ket_sent}</div></div>'
            f'<div class="metric-cell"><div class="metric-label">Ketiganya Sepakat</div>'
            f'<div class="metric-value">{persen_sepakat}%</div>'
            f'<div class="metric-note">{sepakat} dari {len(meta["aspects"])} bagian sama</div></div>'
            f'<div class="metric-cell"><div class="metric-label">Tingkat Keyakinan</div>'
            f'<div class="metric-value">{avg_conf_bert}%</div>'
            f'<div class="metric-note">Rata-rata pemeriksa utama</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # BARIS 1: HEATMAP KESEPAKATAN + DUMBBELL KEYAKINAN
        col_left, col_right = st.columns([1.08, 1.0], gap="medium")

        with col_left:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-head">Hasil Baca 3 Pemeriksa</div>'
                '<div class="section-sub">Hijau berarti dipuji, kuning biasa saja, merah dikeluhkan, abu-abu tidak dibahas. '
                'Jika satu kolom warnanya sama, ketiga pemeriksa sepakat.</div>',
                unsafe_allow_html=True,
            )
            mat_rows = []
            model_order = ["Cepat (DT)", "Kalimat (BiLSTM)", "Utama (IndoBERT)"]
            for m_name, preds in zip(model_order, [pred_dt, pred_lstm, pred_bert]):
                for asp_c, lbl in zip(aspects_cap, preds):
                    mat_rows.append({"Pemeriksa": m_name, "Bagian": asp_c, "Kesan": to_awam(lbl)})
            df_mat = pd.DataFrame(mat_rows)

            heat_tiles = (
                alt.Chart(df_mat)
                .mark_rect(cornerRadius=4, stroke="#FFFFFF", strokeWidth=3)
                .encode(
                    x=alt.X("Bagian:N", sort=aspects_cap, title=None, axis=alt.Axis(labelAngle=-20, orient="top")),
                    y=alt.Y("Pemeriksa:N", sort=model_order, title=None),
                    color=alt.Color(
                        "Kesan:N",
                        scale=alt.Scale(
                            domain=DOMAIN_AWAM,
                            range=["#DCEAE3", "#F2E7CF", "#EED6D2", "#F1EFEA"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Pemeriksa:N", "Bagian:N", "Kesan:N"],
                )
            )
            heat_txt = (
                alt.Chart(df_mat)
                .mark_text(fontSize=9.5, font="IBM Plex Sans", fontWeight=600)
                .encode(
                    x=alt.X("Bagian:N", sort=aspects_cap),
                    y=alt.Y("Pemeriksa:N", sort=model_order),
                    text="Kesan:N",
                    color=alt.Color(
                        "Kesan:N",
                        scale=alt.Scale(
                            domain=DOMAIN_AWAM,
                            range=["#2E5445", "#7A5C24", "#873A32", "#78716C"],
                        ),
                        legend=None,
                    ),
                )
            )
            st.altair_chart(
                style_chart((heat_tiles + heat_txt).properties(height=235)),
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_right:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-head">Seberapa Yakin Sistem?</div>'
                '<div class="section-sub">Makin jauh titik ke kanan (mendekati 100%), makin yakin sistem terhadap jawabannya.</div>',
                unsafe_allow_html=True,
            )
            dumb_rows = []
            for idx, asp_c in enumerate(aspects_cap):
                dumb_rows.append(
                    {
                        "Bagian": asp_c,
                        "Pemeriksa": "Pemeriksa Utama (IndoBERT)",
                        "Kesan": to_awam(pred_bert[idx]),
                        "Keyakinan": round(float(np.max(probs_bert[idx])) * 100, 1),
                    }
                )
                dumb_rows.append(
                    {
                        "Bagian": asp_c,
                        "Pemeriksa": "Pemeriksa Kalimat (BiLSTM)",
                        "Kesan": to_awam(pred_lstm[idx]),
                        "Keyakinan": round(float(np.max(probs_lstm[idx])) * 100, 1),
                    }
                )
            df_dumb = pd.DataFrame(dumb_rows)

            connector = (
                alt.Chart(df_dumb)
                .mark_line(color="#CFCAC0", strokeWidth=2)
                .encode(
                    y=alt.Y("Bagian:N", sort=aspects_cap, title=None),
                    x=alt.X("Keyakinan:Q", scale=alt.Scale(domain=[0, 105]), title="Keyakinan (%)"),
                    detail="Bagian:N",
                )
            )
            dots = (
                alt.Chart(df_dumb)
                .mark_circle(size=125, opacity=1)
                .encode(
                    y=alt.Y("Bagian:N", sort=aspects_cap, title=None),
                    x=alt.X("Keyakinan:Q", scale=alt.Scale(domain=[0, 105])),
                    color=alt.Color(
                        "Pemeriksa:N",
                        scale=alt.Scale(
                            domain=list(WARNA_MODEL.keys()),
                            range=list(WARNA_MODEL.values()),
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Bagian:N"),
                        alt.Tooltip("Pemeriksa:N"),
                        alt.Tooltip("Kesan:N"),
                        alt.Tooltip("Keyakinan:Q", format=".1f", title="Keyakinan (%)"),
                    ],
                )
            )
            st.altair_chart(
                style_chart((connector + dots).properties(height=235)),
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # BARIS 2: PELUANG TIAP KESAN + TABEL RINGKAS
        col_spec, col_tbl = st.columns([1.12, 0.98], gap="medium")

        with col_spec:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            h_col, sw_col = st.columns([2.1, 1.4])
            with h_col:
                st.markdown(
                    '<div class="section-head">Peluang Tiap Kesan</div>'
                    '<div class="section-sub">Lebar warna menunjukkan besarnya kemungkinan masing-masing kesan.</div>',
                    unsafe_allow_html=True,
                )
            with sw_col:
                sumber_prob = st.selectbox(
                    "Pemeriksa",
                    ["Pemeriksa Utama (IndoBERT)", "Pemeriksa Kalimat (BiLSTM)"],
                    label_visibility="collapsed",
                    key="prob_model_pick",
                )

            p_mat = probs_bert if "IndoBERT" in sumber_prob else probs_lstm
            spec_rows = []
            for idx, asp_c in enumerate(aspects_cap):
                for j, lbl in enumerate(meta["labels"]):
                    k_lbl = to_awam(lbl)
                    spec_rows.append(
                        {
                            "Bagian": asp_c,
                            "Kesan": k_lbl,
                            "Urutan": ORDER_AWAM.get(k_lbl, 9),
                            "Peluang": round(float(p_mat[idx][j]) * 100, 1),
                        }
                    )
            df_spec = pd.DataFrame(spec_rows)
            spec_chart = (
                alt.Chart(df_spec)
                .mark_bar(height=16, cornerRadius=2, stroke="#FFFFFF", strokeWidth=1)
                .encode(
                    y=alt.Y("Bagian:N", sort=aspects_cap, title=None),
                    x=alt.X("Peluang:Q", stack="normalize", axis=alt.Axis(format="%", title="Porsi (%)")),
                    color=alt.Color(
                        "Kesan:N",
                        scale=alt.Scale(
                            domain=DOMAIN_AWAM,
                            range=[WARNA_SENTIMEN[k] for k in DOMAIN_AWAM],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    order=alt.Order("Urutan:Q"),
                    tooltip=[
                        alt.Tooltip("Bagian:N"),
                        alt.Tooltip("Kesan:N"),
                        alt.Tooltip("Peluang:Q", format=".1f", title="Peluang (%)"),
                    ],
                )
                .properties(height=265)
            )
            st.altair_chart(style_chart(spec_chart), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_tbl:
            rows_html = []
            for asp, p_dt, p_ls, p_bt in zip(meta["aspects"], pred_dt, pred_lstm, pred_bert):
                rows_html.append(
                    f"<tr><td><strong>{asp.capitalize()}</strong></td>"
                    f"<td>{badge_html(p_dt)}</td>"
                    f"<td>{badge_html(p_ls)}</td>"
                    f"<td>{badge_html(p_bt)}</td></tr>"
                )
            st.markdown(
                f'<div class="chart-frame">'
                f'<div class="section-head">Tabel Perbandingan</div>'
                f'<div class="section-sub">Hasil baca tiap pemeriksa pada 7 bagian hotel.</div>'
                f'<table class="ed-table">'
                f'<thead><tr><th>Bagian</th><th>Cepat</th><th>Kalimat</th><th>Utama</th></tr></thead>'
                f'<tbody>{"".join(rows_html)}</tbody></table>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # SARAN PRAKTIS
        st.markdown('<div class="rule-line"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-head">Apa Artinya dan Apa yang Sebaiknya Dilakukan?</div>'
            '<div class="section-sub">Saran otomatis yang dirangkum dari hasil pemeriksa utama.</div>',
            unsafe_allow_html=True,
        )
        aspek_pos = [a for a, p in zip(meta["aspects"], pred_bert) if p == "positif"]
        aspek_net = [a for a, p in zip(meta["aspects"], pred_bert) if p == "netral"]
        aspek_neg = [a for a, p in zip(meta["aspects"], pred_bert) if p == "negatif"]

        s_col1, s_col2 = st.columns(2, gap="medium")
        with s_col1:
            poin_ops = []
            for asp in aspek_neg:
                poin_ops.append(f"<li><strong>{asp.capitalize()} dikeluhkan:</strong> {SARAN_OPERASIONAL[asp]}</li>")
            for asp in aspek_net:
                poin_ops.append(f"<li><strong>{asp.capitalize()} biasa saja:</strong> {SARAN_OPERASIONAL[asp]}</li>")
            if not poin_ops:
                if aspek_pos:
                    poin_ops.append(f"<li>Semua bagian yang disebut ({', '.join(a.capitalize() for a in aspek_pos)}) mendapat pujian. Pertahankan kualitas ini.</li>")
                else:
                    poin_ops.append("<li>Ulasan ini belum menyebut keluhan atau pujian spesifik pada layanan hotel.</li>")
            cls_box = "note-box warn" if aspek_neg else "note-box ok"
            st.markdown(
                f'<div class="{cls_box}">'
                f'<div class="note-kicker">Saran untuk Pengelola Hotel</div>'
                f'<ul class="note-list">{"".join(poin_ops)}</ul>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with s_col2:
            poin_tamu = []
            if aspek_pos:
                poin_tamu.append(f"<li><strong>Kelebihan yang dipuji:</strong> {', '.join(a.capitalize() for a in aspek_pos)}.</li>")
            for asp in aspek_neg:
                poin_tamu.append(f"<li><strong>Cek bagian {asp}:</strong> {SARAN_TAMU[asp]}</li>")
            if not poin_tamu:
                poin_tamu.append("<li>Ulasan ini masih umum. Buka menu <strong>Saran Hotel</strong> di sebelah kiri untuk mencari ulasan sesuai kebutuhanmu.</li>")
            st.markdown(
                f'<div class="note-box">'
                f'<div class="note-kicker">Saran untuk Calon Tamu</div>'
                f'<ul class="note-list">{"".join(poin_tamu)}</ul>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Lihat rincian angka teknis (untuk kebutuhan laporan/penelitian)"):
            t1, t2 = st.tabs(["IndoBERT + LoRA", "Multi-Aspect BiLSTM"])
            with t1:
                df_pb = pd.DataFrame(probs_bert, columns=[f"{to_awam(l)} ({l})" for l in meta["labels"]])
                df_pb.insert(0, "Bagian", aspects_cap)
                df_pb.insert(1, "Hasil", [to_awam(p) for p in pred_bert])
                st.dataframe(
                    df_pb.style.format({f"{to_awam(l)} ({l})": "{:.1%}" for l in meta["labels"]}),
                    use_container_width=True,
                    hide_index=True,
                )
            with t2:
                df_pl = pd.DataFrame(probs_lstm, columns=[f"{to_awam(l)} ({l})" for l in meta["labels"]])
                df_pl.insert(0, "Bagian", aspects_cap)
                df_pl.insert(1, "Hasil", [to_awam(p) for p in pred_lstm])
                st.dataframe(
                    df_pl.style.format({f"{to_awam(l)} ({l})": "{:.1%}" for l in meta["labels"]}),
                    use_container_width=True,
                    hide_index=True,
                )


# ==========================================
# HALAMAN 2: RINGKASAN DATA
# ==========================================
elif nav_page == "Ringkasan Data":
    st.markdown(
        '<h1 class="page-title">Ringkasan dari Semua Ulasan</h1>'
        '<p class="page-desc">Gambaran besar hal apa yang paling sering dipuji dan paling sering dikeluhkan tamu '
        'berdasarkan ribuan ulasan yang tersimpan.</p>',
        unsafe_allow_html=True,
    )

    if not dataset_ok:
        st.info("File `dataset_final.csv` belum ditemukan di folder yang sama dengan `app.py`.")
        st.stop()

    rating_col = detect_column(df_raw, ["bintang", "rating", "stars", "skor"])
    text_col = detect_column(df_raw, ["teks", "ulasan", "review", "text", "komentar"])
    df_ds = df_raw.copy()

    if rating_col is not None:
        df_ds["_rating_num"] = pd.to_numeric(df_ds[rating_col], errors="coerce")
        valid_stars = sorted(df_ds["_rating_num"].dropna().unique().tolist())
        if len(valid_stars) >= 2:
            lo_s, hi_s = int(min(valid_stars)), int(max(valid_stars))
            f_col1, f_col2 = st.columns([2, 3])
            with f_col1:
                star_range = st.slider("Pilih rentang bintang hotel", min_value=lo_s, max_value=hi_s, value=(lo_s, hi_s))
            df_ds = df_ds[df_ds["_rating_num"].between(star_range[0], star_range[1]) | df_ds["_rating_num"].isna()]
            with f_col2:
                jml_tampil = f"{len(df_ds):,}".replace(",", ".")
                jml_semua = f"{len(df_raw):,}".replace(",", ".")
                st.markdown(
                    f'<div class="field-hint" style="padding-top:1.7rem;">Menampilkan '
                    f'<strong style="color:#1C1917;">{jml_tampil}</strong> dari {jml_semua} ulasan.</div>',
                    unsafe_allow_html=True,
                )

    df_sum = compute_aspect_summary(df_ds, meta["aspects"])
    if df_sum.empty:
        st.warning("Kolom penilaian 7 bagian hotel tidak ditemukan di file data.")
        st.stop()

    top_asp = df_sum.sort_values("NSS", ascending=False).iloc[0]
    weak_asp = df_sum.sort_values("NSS", ascending=True).iloc[0]
    if rating_col is not None and df_ds["_rating_num"].notna().any():
        kpi_rating = f"{df_ds['_rating_num'].mean():.2f} ★"
        kpi_rating_sub = "Rata-rata nilai bintang"
    else:
        kpi_rating = f"{df_sum['PosRate'].mean():.1f}%"
        kpi_rating_sub = "Rata-rata porsi pujian"

    st.markdown(
        f'<div class="metric-strip">'
        f'<div class="metric-cell"><div class="metric-label">Jumlah Ulasan</div>'
        f'<div class="metric-value">{f"{len(df_ds):,}".replace(",", ".")}</div>'
        f'<div class="metric-note">Tersedia untuk dihitung</div></div>'
        f'<div class="metric-cell"><div class="metric-label">Nilai Rata-rata</div>'
        f'<div class="metric-value">{kpi_rating}</div>'
        f'<div class="metric-note">{kpi_rating_sub}</div></div>'
        f'<div class="metric-cell"><div class="metric-label">Paling Dipuji</div>'
        f'<div class="metric-value">{top_asp["Aspek"]}</div>'
        f'<div class="metric-note">Skor keseimbangan {top_asp["NSS"]:+.1f}</div></div>'
        f'<div class="metric-cell"><div class="metric-label">Paling Dikeluhkan</div>'
        f'<div class="metric-value">{weak_asp["Aspek"]}</div>'
        f'<div class="metric-note">Skor keseimbangan {weak_asp["NSS"]:+.1f}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    col_d1, col_d2 = st.columns([1.15, 0.95], gap="medium")
    sort_nss = df_sum.sort_values("NSS", ascending=False)["Aspek"].tolist()

    with col_d1:
        st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-head">Perbandingan Pujian vs Keluhan</div>'
            '<div class="section-sub">Batang merah ke kiri berarti jumlah keluhan; batang hijau ke kanan berarti jumlah pujian.</div>',
            unsafe_allow_html=True,
        )
        div_rows = []
        for _, r in df_sum.iterrows():
            div_rows.append({"Bagian": r["Aspek"], "Jenis": "Dikeluhkan", "Nilai": -int(r["Negatif"]), "Jumlah": int(r["Negatif"])})
            div_rows.append({"Bagian": r["Aspek"], "Jenis": "Dipuji", "Nilai": int(r["Positif"]), "Jumlah": int(r["Positif"])})
        df_div = pd.DataFrame(div_rows)

        bars_div = (
            alt.Chart(df_div)
            .mark_bar(height=18, cornerRadius=2)
            .encode(
                y=alt.Y("Bagian:N", sort=sort_nss, title=None),
                x=alt.X("Nilai:Q", title="← Keluhan  |  Jumlah Ulasan  |  Pujian →"),
                color=alt.Color(
                    "Jenis:N",
                    scale=alt.Scale(domain=["Dikeluhkan", "Dipuji"], range=[WARNA_SENTIMEN["Dikeluhkan"], WARNA_SENTIMEN["Dipuji"]]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[alt.Tooltip("Bagian:N"), alt.Tooltip("Jenis:N"), alt.Tooltip("Jumlah:Q", format=",")],
            )
        )
        zero_rule = alt.Chart(pd.DataFrame({"Nilai": [0]})).mark_rule(color=WARNA_INK, strokeWidth=1).encode(x="Nilai:Q")
        st.altair_chart(style_chart((bars_div + zero_rule).properties(height=275)), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_d2:
        st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-head">Skor Keseimbangan Tiap Bagian</div>'
            '<div class="section-sub">Titik di kanan garis tengah menandakan pujian lebih banyak daripada keluhan.</div>',
            unsafe_allow_html=True,
        )
        df_lol = df_sum.copy()
        df_lol["Zero"] = 0
        df_lol["Kondisi"] = np.where(df_lol["NSS"] >= 0, "Lebih banyak pujian", "Lebih banyak keluhan")

        stems = (
            alt.Chart(df_lol)
            .mark_rule(strokeWidth=2, color="#CFCAC0")
            .encode(
                y=alt.Y("Aspek:N", sort=sort_nss, title=None),
                x=alt.X("Zero:Q", scale=alt.Scale(domain=[-100, 100]), title="Skor (-100 s.d. +100)"),
                x2="NSS:Q",
            )
        )
        l_dots = (
            alt.Chart(df_lol)
            .mark_circle(size=130, opacity=1)
            .encode(
                y=alt.Y("Aspek:N", sort=sort_nss, title=None),
                x=alt.X("NSS:Q", scale=alt.Scale(domain=[-100, 100])),
                color=alt.Color(
                    "Kondisi:N",
                    scale=alt.Scale(
                        domain=["Lebih banyak pujian", "Lebih banyak keluhan"],
                        range=[WARNA_SENTIMEN["Dipuji"], WARNA_SENTIMEN["Dikeluhkan"]],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("Aspek:N"),
                    alt.Tooltip("NSS:Q", format="+.1f", title="Skor Keseimbangan"),
                    alt.Tooltip("PosRate:Q", format=".1f", title="Dipuji (%)"),
                    alt.Tooltip("NegRate:Q", format=".1f", title="Dikeluhkan (%)"),
                ],
            )
        )
        l_zero = alt.Chart(pd.DataFrame({"Zero": [0]})).mark_rule(color=WARNA_INK, strokeDash=[3, 3], strokeWidth=1).encode(x="Zero:Q")
        st.altair_chart(style_chart((stems + l_dots + l_zero).properties(height=275)), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if rating_col is not None and df_ds["_rating_num"].notna().any():
        col_r1, col_r2 = st.columns([0.92, 1.18], gap="medium")

        with col_r1:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-head">Sebaran Nilai Bintang</div>'
                '<div class="section-sub">Garis putus-putus menunjukkan posisi rata-rata nilai bintang.</div>',
                unsafe_allow_html=True,
            )
            df_star = df_ds["_rating_num"].dropna().round().astype(int).value_counts().sort_index().reset_index()
            df_star.columns = ["BintangNum", "Jumlah"]
            mean_val = float(df_ds["_rating_num"].mean())

            star_bars = (
                alt.Chart(df_star)
                .mark_bar(size=30, color="#2F3E46", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        "BintangNum:Q",
                        scale=alt.Scale(domain=[0.4, 5.6]),
                        axis=alt.Axis(values=[1, 2, 3, 4, 5], labelExpr="datum.value + ' ★'", title=None),
                    ),
                    y=alt.Y("Jumlah:Q", title="Jumlah Ulasan"),
                    tooltip=[alt.Tooltip("BintangNum:Q", title="Bintang"), alt.Tooltip("Jumlah:Q", format=",")],
                )
            )
            mean_line = alt.Chart(pd.DataFrame({"BintangNum": [mean_val]})).mark_rule(color=WARNA_SENTIMEN["Dikeluhkan"], strokeDash=[4, 4], strokeWidth=1.5).encode(x="BintangNum:Q")
            st.altair_chart(style_chart((star_bars + mean_line).properties(height=265)), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_r2:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-head">Persentase Pujian per Bintang</div>'
                '<div class="section-sub">Kotak hijau gelap berarti hampir semua tamu memuji bagian tersebut; merah muda berarti banyak keluhan.</div>',
                unsafe_allow_html=True,
            )
            hm_rows = []
            for st_val in sorted(df_ds["_rating_num"].dropna().round().astype(int).unique().tolist()):
                sub_s = df_ds[df_ds["_rating_num"].round() == st_val]
                for asp in meta["aspects"]:
                    if asp not in sub_s.columns:
                        continue
                    vc = sub_s[asp].astype(str).str.strip().str.lower().value_counts()
                    p_c, n_c, nt_c = int(vc.get("positif", 0)), int(vc.get("negatif", 0)), int(vc.get("netral", 0))
                    ment = p_c + n_c + nt_c
                    if ment > 0:
                        hm_rows.append({"Bintang": f"{st_val} ★", "Bagian": asp.capitalize(), "PersenDipuji": round((p_c / ment) * 100, 1), "Terbahas": ment})
            df_hm = pd.DataFrame(hm_rows)
            if not df_hm.empty:
                aspects_cap = [a.capitalize() for a in meta["aspects"]]
                hm_rect = (
                    alt.Chart(df_hm)
                    .mark_rect(cornerRadius=3, stroke="#FFFFFF", strokeWidth=2)
                    .encode(
                        x=alt.X("Bintang:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Bagian:N", sort=aspects_cap, title=None),
                        color=alt.Color(
                            "PersenDipuji:Q",
                            scale=alt.Scale(domain=[0, 50, 100], range=["#E6C7C2", "#F4EFE6", "#BDD5C9"]),
                            legend=alt.Legend(title="% Dipuji", orient="right"),
                        ),
                        tooltip=[
                            alt.Tooltip("Bintang:N"),
                            alt.Tooltip("Bagian:N"),
                            alt.Tooltip("PersenDipuji:Q", format=".1f", title="Dipuji (%)"),
                            alt.Tooltip("Terbahas:Q", format=",", title="Jumlah Dibahas"),
                        ],
                    )
                )
                hm_lbl = (
                    alt.Chart(df_hm)
                    .mark_text(fontSize=10, font="IBM Plex Sans", fontWeight=600, color=WARNA_INK)
                    .encode(x="Bintang:N", y=alt.Y("Bagian:N", sort=aspects_cap), text=alt.Text("PersenDipuji:Q", format=".0f"))
                )
                st.altair_chart(style_chart((hm_rect + hm_lbl).properties(height=265)), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-head" style="margin-top:0.4rem;">Tabel Angka Ringkas</div>', unsafe_allow_html=True)
    st.dataframe(
        df_sum[["Aspek", "Positif", "Netral", "Negatif", "None", "VolumePct", "PosRate", "NegRate", "NSS"]].rename(
            columns={
                "Aspek": "Bagian",
                "Positif": "Dipuji",
                "Netral": "Biasa saja",
                "Negatif": "Dikeluhkan",
                "None": "Tidak dibahas",
                "VolumePct": "Sering dibahas (%)",
                "PosRate": "Dipuji (%)",
                "NegRate": "Dikeluhkan (%)",
                "NSS": "Skor Keseimbangan",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Cari kata tertentu di dalam ulasan tamu"):
        cari_kw = st.text_input("Ketik kata yang ingin dicari", placeholder="contoh: kolam, ac, sarapan, bau...")
        df_view = df_ds
        if cari_kw.strip() and text_col is not None:
            df_view = df_ds[df_ds[text_col].astype(str).str.contains(re.escape(cari_kw.strip()), case=False, na=False)]
        cols_show = [c for c in [text_col, rating_col] + meta["aspects"] if c is not None and c in df_view.columns]
        st.dataframe(df_view[cols_show].head(20), use_container_width=True, hide_index=True)


# ==========================================
# HALAMAN 3: SARAN HOTEL
# ==========================================
elif nav_page == "Saran Hotel":
    st.markdown(
        '<h1 class="page-title">Saran & Pilihan Hotel</h1>'
        '<p class="page-desc">Pilih hal yang paling penting untukmu agar sistem mencarikan rangkuman hotel '
        'terbaik atau menunjukkan bagian layanan yang perlu segera dibenahi.</p>',
        unsafe_allow_html=True,
    )

    if not dataset_ok:
        st.info("File `dataset_final.csv` belum tersedia, jadi saran berbasis data belum dapat ditampilkan.")
        st.stop()

    hotel_col = detect_column(df_raw, ["nama_hotel", "hotel_name", "hotel", "properti", "property", "penginapan", "nama"])
    rating_col = detect_column(df_raw, ["bintang", "rating", "stars", "skor"])
    text_col = detect_column(df_raw, ["teks", "ulasan", "review", "text", "komentar"])
    aspects_cap = [a.capitalize() for a in meta["aspects"]]

    if hotel_col is not None:
        f1, f2 = st.columns([2.2, 1.0])
        with f1:
            prio_cap = st.multiselect(
                "Bagian apa yang paling kamu utamakan?",
                options=aspects_cap,
                default=["Kamar", "Kebersihan", "Harga"] if "kebersihan" in meta["aspects"] else aspects_cap[:3],
            )
        with f2:
            max_cnt = int(df_raw.groupby(hotel_col).size().max())
            min_ulasan = st.number_input("Minimal ulasan", min_value=1, max_value=max(max_cnt, 1), value=min(5, max_cnt))

        df_rank = compute_hotel_ranking(df_raw, hotel_col, rating_col, meta["aspects"], [p.lower() for p in prio_cap], int(min_ulasan))
        if df_rank.empty:
            st.warning("Tidak ada hotel dengan jumlah ulasan sebanyak itu. Turunkan angka minimal ulasan.")
            st.stop()

        col_rec, col_sc = st.columns([1.22, 1.0], gap="medium")
        with col_rec:
            st.markdown('<div class="section-head">Pilihan Hotel Teratas</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="section-sub">Diurutkan berdasarkan prioritas: {", ".join(prio_cap) if prio_cap else "Semua bagian"}.</div>',
                unsafe_allow_html=True,
            )
            for idx, row in df_rank.head(5).iterrows():
                bintang_txt = f"{row['Rating']:.2f} ★ · " if row["Rating"] is not None else ""
                tag_kuat = "".join(f'<span class="tag tag-positif">Unggul: {k}</span>' for k in row["Keunggulan"])
                tag_cek = "".join(f'<span class="tag tag-negatif">Cek: {k}</span>' for k in row["PerluCek"])
                st.markdown(
                    f'<div class="hotel-card">'
                    f'<div class="hotel-head">'
                    f'<div><span class="hotel-rank">0{idx+1}</span><span class="hotel-name">{row["Hotel"]}</span></div>'
                    f'<div class="hotel-score">{row["Skor"]:.1f} / 100</div>'
                    f'</div>'
                    f'<div style="font-size:0.81rem;color:#57534E;">{bintang_txt}{row["Ulasan"]:,} ulasan tamu</div>'
                    f'<div class="bar-track"><div class="bar-fill" style="width:{min(max(row["Skor"], 0), 100):.1f}%;"></div></div>'
                    f'<div class="pill-row">{tag_kuat}{tag_cek}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with col_sc:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-head">Perbandingan Skor & Jumlah Ulasan</div>'
                '<div class="section-sub">Makin ke kanan atas berarti makin banyak ulasannya dan makin baik penilaiannya.</div>',
                unsafe_allow_html=True,
            )
            sc_chart = (
                alt.Chart(df_rank.head(25))
                .mark_circle(size=105, opacity=0.88, color="#2F3E46")
                .encode(
                    x=alt.X("Ulasan:Q", title="Jumlah Ulasan"),
                    y=alt.Y("Skor:Q", scale=alt.Scale(domain=[max(0, df_rank["Skor"].min() - 5), 100]), title="Skor (0–100)"),
                    tooltip=["Hotel:N", "Ulasan:Q", alt.Tooltip("Skor:Q", format=".1f")],
                )
            )
            sc_lbl = alt.Chart(df_rank.head(6)).mark_text(dy=-10, fontSize=10, color=WARNA_INK, font="IBM Plex Sans").encode(x="Ulasan:Q", y="Skor:Q", text="Hotel:N")
            st.altair_chart(style_chart((sc_chart + sc_lbl).properties(height=330)), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            pilihan_hotel = st.selectbox("Lihat saran perbaikan untuk hotel:", df_rank["Hotel"].tolist())
            row_h = df_rank[df_rank["Hotel"] == pilihan_hotel].iloc[0]
            neg_asps = sorted([(k, v["neg"]) for k, v in row_h["Detail"].items() if v["neg"] > 0], key=lambda x: x[1], reverse=True)[:3]
            li_h = "".join(f"<li><strong>{k.capitalize()} ({cnt} keluhan):</strong> {SARAN_OPERASIONAL[k]}</li>" for k, cnt in neg_asps) if neg_asps else "<li>Tidak ada keluhan utama yang menonjol.</li>"
            st.markdown(
                f'<div class="note-box warn"><div class="note-kicker">Saran untuk {pilihan_hotel}</div>'
                f'<ul class="note-list">{li_h}</ul></div>',
                unsafe_allow_html=True,
            )

    else:
        st.markdown(
            '<div class="note-box" style="border-top-color:#9E7835;">'
            '<div class="note-kicker">Info Data</div>'
            '<div style="font-size:0.87rem;color:#44403C;line-height:1.5;">'
            'File ulasan saat ini belum mencantumkan kolom nama hotel (seperti <code>nama_hotel</code>). '
            'Jika nanti ditambahkan, daftar peringkat hotel akan muncul otomatis. '
            'Saat ini kamu tetap bisa melihat <strong>bagian layanan yang paling perlu diperbaiki</strong> '
            'dan <strong>mencari contoh ulasan sesuai kriteriamu</strong> di bawah ini.'
            '</div></div>',
            unsafe_allow_html=True,
        )

        df_sum = compute_aspect_summary(df_raw, meta["aspects"])
        col_q, col_prio = st.columns([1.2, 0.95], gap="medium")

        with col_q:
            st.markdown('<div class="chart-frame">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-head">Bagian Mana yang Perlu Diperbaiki Duluan?</div>'
                '<div class="section-sub">Titik di kanan atas adalah bagian yang paling sering dibahas sekaligus paling sering dikeluhkan.</div>',
                unsafe_allow_html=True,
            )
            med_vol = float(df_sum["VolumePct"].median())
            med_neg = float(df_sum["NegRate"].median())

            df_q = df_sum.copy()
            df_q["Status"] = np.where(
                (df_q["VolumePct"] >= med_vol) & (df_q["NegRate"] >= med_neg),
                "Perlu segera diperbaiki",
                np.where(df_q["NegRate"] >= med_neg, "Perlu dipantau", "Sudah cukup baik"),
            )

            v_rule = alt.Chart(pd.DataFrame({"VolumePct": [med_vol]})).mark_rule(color="#C8C2B8", strokeDash=[4, 4]).encode(x="VolumePct:Q")
            h_rule = alt.Chart(pd.DataFrame({"NegRate": [med_neg]})).mark_rule(color="#C8C2B8", strokeDash=[4, 4]).encode(y="NegRate:Q")
            pts = (
                alt.Chart(df_q)
                .mark_circle(size=185, opacity=0.92)
                .encode(
                    x=alt.X("VolumePct:Q", title="Seberapa sering dibahas (%)"),
                    y=alt.Y("NegRate:Q", title="Persentase keluhan (%)"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["Perlu segera diperbaiki", "Perlu dipantau", "Sudah cukup baik"],
                            range=[WARNA_SENTIMEN["Dikeluhkan"], WARNA_SENTIMEN["Biasa saja"], WARNA_SENTIMEN["Dipuji"]],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Aspek:N", title="Bagian"),
                        alt.Tooltip("VolumePct:Q", format=".1f", title="Sering dibahas (%)"),
                        alt.Tooltip("NegRate:Q", format=".1f", title="Keluhan (%)"),
                        alt.Tooltip("PosRate:Q", format=".1f", title="Dipuji (%)"),
                    ],
                )
            )
            lbls = alt.Chart(df_q).mark_text(dy=-14, fontSize=11, font="IBM Plex Sans", fontWeight=600, color=WARNA_INK).encode(x="VolumePct:Q", y="NegRate:Q", text="Aspek:N")
            st.altair_chart(style_chart((v_rule + h_rule + pts + lbls).properties(height=305)), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_prio:
            st.markdown('<div class="section-head">Urutan Saran Perbaikan</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Diurutkan dari persentase keluhan paling besar.</div>', unsafe_allow_html=True)
            for idx_w, (_, rw) in enumerate(df_sum.sort_values("NegRate", ascending=False).head(4).iterrows(), start=1):
                cls_t = "tag-negatif" if rw["NegRate"] >= med_neg else "tag-netral"
                st.markdown(
                    f'<div class="hotel-card" style="padding:0.88rem 1.08rem;margin-bottom:0.65rem;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">'
                    f'<span><span class="hotel-rank">0{idx_w}</span><strong style="font-size:0.95rem;">{rw["Aspek"]}</strong></span>'
                    f'<span class="tag {cls_t}">{rw["NegRate"]:.1f}% dikeluhkan</span>'
                    f'</div>'
                    f'<div style="font-size:0.83rem;color:#57534E;line-height:1.48;">{SARAN_OPERASIONAL[rw["AspekKey"]]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="rule-line"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-head">Cari Pengalaman Menginap Sesuai Keinginanmu</div>'
            '<div class="section-sub">Tentukan bagian yang wajib dipuji dan bagian yang tidak boleh ada keluhan.</div>',
            unsafe_allow_html=True,
        )
        fc1, fc2 = st.columns(2)
        with fc1:
            wajib_pos = st.multiselect(
                "Harus dipuji pada bagian:",
                options=aspects_cap,
                default=["Kamar", "Kebersihan"] if "kebersihan" in meta["aspects"] else aspects_cap[:2],
            )
        with fc2:
            hindari_neg = st.multiselect(
                "Jangan ada keluhan pada bagian:",
                options=aspects_cap,
                default=["Harga"] if "harga" in meta["aspects"] else [],
            )

        df_match = df_raw.copy()
        for wp in wajib_pos:
            if wp.lower() in df_match.columns:
                df_match = df_match[df_match[wp.lower()] == "positif"]
        for hn in hindari_neg:
            if hn.lower() in df_match.columns:
                df_match = df_match[df_match[hn.lower()] != "negatif"]

        if rating_col is not None:
            df_match["_r"] = pd.to_numeric(df_match[rating_col], errors="coerce")
            df_match = df_match.sort_values("_r", ascending=False)

        rasio_cocok = round((len(df_match) / max(len(df_raw), 1)) * 100, 1)
        jml_cocok = f"{len(df_match):,}".replace(",", ".")
        st.markdown(
            f'<div style="font-size:0.87rem;color:#44403C;margin:0.4rem 0 0.85rem 0;">'
            f'Ditemukan <strong style="color:#1C1917;">{jml_cocok}</strong> ulasan yang cocok '
            f'({rasio_cocok}% dari seluruh ulasan).</div>',
            unsafe_allow_html=True,
        )

        if not df_match.empty and text_col is not None:
            for _, rm in df_match.head(4).iterrows():
                star_txt = f"{rm[rating_col]} ★" if (rating_col is not None and pd.notna(rm[rating_col])) else ""
                badges = []
                for asp in meta["aspects"]:
                    if asp in df_match.columns and rm[asp] != "none":
                        lbl = rm[asp]
                        cls_b = f"tag-{lbl}" if lbl in {"positif", "negatif", "netral"} else ""
                        badges.append(f'<span class="tag {cls_b}">{asp.capitalize()}: {to_awam(lbl)}</span>')
                st.markdown(
                    f'<div class="hotel-card" style="padding:0.95rem 1.2rem;">'
                    f'<div style="font-size:0.9rem;color:#1C1917;line-height:1.55;margin-bottom:0.5rem;">'
                    f'"{str(rm[text_col]).strip()}"</div>'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">'
                    f'<div class="pill-row" style="margin-top:0;">{"".join(badges)}</div>'
                    f'<span style="font-family:IBM Plex Mono,monospace;font-size:0.75rem;color:#57534E;">{star_txt}</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
        elif df_match.empty:
            st.info("Belum ada ulasan yang cocok dengan semua pilihan tersebut. Coba kurangi salah satu filter.")