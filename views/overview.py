"""Halaman Overview — Hero StrokeSight, kartu KPI dataset, dan ringkasan model terbaik."""

from __future__ import annotations

import streamlit as st

from config.brand import BRAND_NAME, TAGLINE
from src.eda_utils import get_summary
from src.evaluate import get_model_metrics
from views.ui_components import render_footer, switch_to_page


def render() -> None:
    summary = get_summary()
    metrics = get_model_metrics()
    best = metrics.get("best_model", {})

    # Hero Card dengan ilustrasi SVG geometris & CTA
    st.markdown(
        f"""
        <div class="ss-hero-card">
            <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 24px;">
                <div style="flex: 1.5; min-width: 280px;">
                    <div class="ss-pill-row">
                        <span class="ss-chip">⚡ KNN · Random Forest · XGBoost</span>
                        <span class="ss-chip">📊 Dataset: {summary['total_patients']:,} pasien</span>
                        <span class="ss-chip">🏆 Terbaik: {best.get('name', 'XGBoost')} (AUC {best.get('roc_auc', 0):.3f})</span>
                    </div>
                    <h1 class="ss-page-title">
                        <span class="ss-gradient-text">{BRAND_NAME}</span>
                    </h1>
                    <p class="ss-page-subtitle" style="font-size: 1.08rem; max-width: 640px;">
                        {TAGLINE}. Analisis faktor risiko medis dan gaya hidup secara interaktif,
                        dilengkapi kalibrasi probabilitas, interpretabilitas SHAP, dan asisten AI.
                    </p>
                </div>
                <div style="flex: 0.7; min-width: 180px; display: flex; justify-content: center;">
                    <svg class="ss-hero-svg" width="180" height="150" viewBox="0 0 220 180" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <defs>
                            <linearGradient id="heroGrad" x1="20" y1="20" x2="200" y2="160" gradientUnits="userSpaceOnUse">
                                <stop offset="0%" stop-color="#14B8A6"/>
                                <stop offset="100%" stop-color="#6366F1"/>
                            </linearGradient>
                        </defs>
                        <circle cx="110" cy="90" r="68" stroke="url(#heroGrad)" stroke-width="1.6" stroke-dasharray="6 6" opacity="0.55"/>
                        <circle cx="110" cy="90" r="48" fill="url(#heroGrad)" fill-opacity="0.10" stroke="url(#heroGrad)" stroke-width="2"/>
                        <path d="M44 92H78L92 60L109 120L125 76L138 92H176" stroke="url(#heroGrad)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
                        <circle cx="78" cy="92" r="4" fill="#14B8A6"/>
                        <circle cx="109" cy="120" r="4" fill="#6366F1"/>
                        <circle cx="138" cy="92" r="4" fill="#14B8A6"/>
                    </svg>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.2, 1.3, 2.5])
    with cta1:
        if st.button("🩺 Cek Risiko Sekarang", type="primary", width="stretch"):
            switch_to_page("prediction")
    with cta2:
        if st.button("📊 Lihat Eksplorasi Data", type="secondary", width="stretch"):
            switch_to_page("eda")

    st.markdown("### Ringkasan Dataset Klinis")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Data Pasien", f"{summary['total_patients']:,}")
    k2.metric(
        "Kasus Stroke",
        f"{summary['stroke_cases']:,}",
        delta=f"{summary['stroke_rate_pct']}% positif",
        delta_color="off",
    )
    k3.metric("Rata-rata Usia", f"{summary['avg_age']} thn")
    k4.metric("Rata-rata Glukosa", f"{summary['avg_glucose']} mg/dL")
    k5.metric("Rata-rata BMI", f"{summary['avg_bmi']} kg/m²")

    st.markdown("### Mengapa StrokeSight?")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### 🔬 Bebas Data Leakage")
            st.write(
                "Dataset dibagi **80/20 stratified** sebelum imputasi median BMI, "
                "*StandardScaler*, maupun penanganan kelas tidak seimbang (~4,9% positif)."
            )
    with c2:
        with st.container(border=True):
            st.markdown("#### ⚖️ Probabilitas Terkalibrasi")
            st.write(
                "Output model dikalibrasi dengan **CalibratedClassifierCV** dan dijelaskan "
                "secara lokal per pasien menggunakan nilai **SHAP**."
            )
    with c3:
        with st.container(border=True):
            st.markdown("#### 🤖 Asisten Cerdas & Aman")
            st.write(
                "**StrokeSight Assistant** membantu membaca hasil, simulasi *what-if*, "
                "mengisi form lewat percakapan, serta deteksi darurat gejala stroke."
            )

    render_footer()
