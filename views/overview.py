"""Halaman Beranda (Overview) — Mengikuti tata letak referensi UdaraKu."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from config.fields import PATIENT_PRESETS
from src.eda_utils import get_summary, query_eda
from src.evaluate import get_chart_data, get_feature_importance, get_model_metrics
from src.predict import predict_risk
from src.preprocess import ALL_FEATURES
from views.ui_components import (
    COLOR_AMBER,
    COLOR_NON_STROKE,
    COLOR_SKY,
    COLOR_STROKE,
    get_hero_svg_data_uri,
    render_footer,
    render_risk_badge_html,
    render_topbar,
    style_plotly_fig,
    switch_to_page,
)

FEATURE_LABELS_ID = {
    "age": ("🎂", "Usia"),
    "avg_glucose_level": ("🩸", "Kadar Glukosa"),
    "bmi": ("⚖️", "Indeks Massa Tubuh (BMI)"),
    "hypertension": ("🩺", "Hipertensi"),
    "heart_disease": ("❤️", "Penyakit Jantung"),
    "smoking_status": ("🚬", "Status Merokok"),
    "work_type": ("💼", "Jenis Pekerjaan"),
    "ever_married": ("💍", "Status Pernikahan"),
    "gender": ("👤", "Jenis Kelamin"),
    "Residence_type": ("🏘️", "Tempat Tinggal"),
}


def _aggregate_shap_percent() -> list[tuple[str, str, float]]:
    """Mengagregasi skor SHAP global menjadi persentase relatif per fitur utama."""
    fi = get_feature_importance(top_n=25).get("shap_global_xgboost", [])
    totals = {f: 0.0 for f in ALL_FEATURES}
    for item in fi:
        name = str(item["feature"])
        val = float(item["mean_abs_shap"])
        matched = next((base for base in ALL_FEATURES if name == base or name.startswith(f"{base}_")), None)
        if matched:
            totals[matched] += val

    grand = sum(totals.values()) or 1.0
    ranked = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:6]
    out = []
    for k, v in ranked:
        icon, label = FEATURE_LABELS_ID.get(k, ("•", k))
        out.append((icon, label, round(v / grand * 100.0, 1)))
    return out


def render() -> None:
    render_topbar()

    summary = get_summary()
    metrics = get_model_metrics()
    charts = get_chart_data()
    models_dict = metrics.get("models", {})

    # ======================== HERO BERANDA ========================
    hero_uri = get_hero_svg_data_uri()
    bg_img_html = (
        f'<img src="{hero_uri}" alt="Ilustrasi kesehatan StrokeSight" class="ss-hero-bg-svg" />'
        if hero_uri
        else ""
    )

    with st.container(key="hero"):
        st.markdown(
            f"""
            <div class="ss-hero-wrapper">
                {bg_img_html}
                <div class="ss-hero-content">
                    <div class="ss-hero-badge"><span class="ss-dot-green"></span> CYBER BIO PULSE · PREDIKSI RISIKO STROKE</div>
                    <h1 class="ss-hero-title">Kenali risiko strokemu sejak dini.</h1>
                    <p class="ss-hero-subtitle">
                        Pahami faktor risiko dari rekam medis dan gaya hidup dengan bantuan tiga
                        model machine learning: KNN, Random Forest, dan XGBoost.
                    </p>
                    <svg width="240" height="36" viewBox="0 0 240 36" fill="none" style="margin-top:6px; opacity:0.95;">
                        <path class="ss-ecg-line" d="M2 19H50L62 6L74 30L86 12L96 19H146L156 9L166 27L176 14L184 19H236" stroke="#06B6D4" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
                        <circle class="ss-bio-node" cx="74" cy="30" r="4" fill="#00E5C3"/>
                        <circle class="ss-bio-node" cx="156" cy="9" r="4" fill="#6366F1"/>
                        <circle class="ss-bio-node" cx="234" cy="19" r="4" fill="#14B8A6"/>
                    </svg>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_btn1, c_btn2, _ = st.columns([1.0, 1.0, 2.8])
        with c_btn1:
            if st.button("Cek Risiko →", type="primary", width="stretch", key="hero_cta_pred"):
                switch_to_page("prediction")
        with c_btn2:
            if st.button("📊 Lihat Analisis", type="secondary", width="stretch", key="hero_cta_eda"):
                switch_to_page("eda")

    # ======================== BARIS KARTU 1 (40% + 60%) ========================
    col_left, col_right = st.columns([1.0, 1.45], gap="large")

    # --- KARTU KIRI (PUTIH): Prediksi Risiko Saat Ini ---
    with col_left:
        with st.container(border=True, key="card_risk"):
            h_l1, h_l2 = st.columns([1.25, 1.15], vertical_alignment="center")
            with h_l1:
                st.markdown("#### 🩺 Prediksi Risiko Saat Ini")
            with h_l2:
                has_last = isinstance(st.session_state.get("last_prediction"), dict)
                sample_options = (
                    ["Hasil terakhir saya", "Dewasa Muda Sehat", "Paruh Baya Risiko Sedang", "Lansia Risiko Tinggi"]
                    if has_last
                    else ["Paruh Baya Risiko Sedang", "Dewasa Muda Sehat", "Lansia Risiko Tinggi"]
                )
                chosen_sample = st.selectbox(
                    "Contoh pasien",
                    options=sample_options,
                    label_visibility="collapsed",
                    key="home_sample_select",
                )

            if chosen_sample == "Hasil terakhir saya" and has_last:
                pred = st.session_state["last_prediction"]
            else:
                pred = predict_risk(PATIENT_PRESETS[chosen_sample]["data"], model="all")

            pct = float(pred["risk_percent"])
            lvl = str(pred["risk_level"])
            ring_color = (
                "#22C55E" if lvl == "Rendah" else ("#F5B301" if lvl == "Sedang" else "#EF4444")
            )

            g_col, info_col = st.columns([1.0, 1.25], vertical_alignment="center")
            with g_col:
                fig_ring = go.Figure(
                    data=[
                        go.Pie(
                            values=[max(pct, 0.5), max(100.0 - pct, 0.5)],
                            hole=0.76,
                            marker=dict(colors=[ring_color, "rgba(148,163,184,0.18)"]),
                            textinfo="none",
                            hoverinfo="skip",
                            sort=False,
                            direction="clockwise",
                        )
                    ]
                )
                fig_ring.update_layout(
                    annotations=[
                        dict(
                            text=f"<b>{pct:.1f}%</b><br><span style='font-size:10px'>risiko stroke</span>",
                            x=0.5,
                            y=0.5,
                            font=dict(size=18),
                            showarrow=False,
                        )
                    ],
                    margin=dict(l=4, r=4, t=4, b=4),
                )
                style_plotly_fig(fig_ring, height=175, show_legend=False)
                st.plotly_chart(fig_ring, width="stretch", config={"displayModeBar": False})
                st.markdown(
                    f"<div style='text-align:center;'>{render_risk_badge_html(lvl)}</div>",
                    unsafe_allow_html=True,
                )

            with info_col:
                st.markdown(f"**Risiko {lvl.lower()}**")
                if lvl == "Rendah":
                    st.caption("Profil ini berada di bawah rata-rata populasi dataset (~4,9%). Pertahankan pola hidup sehat dan pemeriksaan rutin.")
                elif lvl == "Sedang":
                    st.caption("Profil ini berada di atas rata-rata populasi. Kontrol tekanan darah, gula darah, dan gaya hidup dapat membantu menekan risiko.")
                else:
                    st.caption("Profil ini memiliki beberapa faktor pendorong risiko signifikan. Disarankan evaluasi kesehatan berkala bersama tenaga medis.")

                all_m = pred["all_models_percent"]
                st.markdown(
                    f"""
                    <div class="ss-mini-stat-grid">
                        <div class="ss-mini-stat-item">
                            <div class="ss-mini-val">{all_m['knn']:.1f}%</div>
                            <div class="ss-mini-lbl">KNN</div>
                        </div>
                        <div class="ss-mini-stat-item">
                            <div class="ss-mini-val">{all_m['rf']:.1f}%</div>
                            <div class="ss-mini-lbl">Random Forest</div>
                        </div>
                        <div class="ss-mini-stat-item">
                            <div class="ss-mini-val">{all_m['xgb']:.1f}%</div>
                            <div class="ss-mini-lbl">XGBoost</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption("Hasil estimasi model machine learning. Bukan diagnosis medis.")
            if st.button("Hitung dengan data saya →", type="primary", key="home_calc_btn"):
                switch_to_page("prediction")

    # --- KARTU KANAN (GELAP DEEP TEAL): Perbandingan Performa Model (ROC Curve) ---
    with col_right:
        with st.container(border=True, key="card_dark_roc"):
            hd1, hd2 = st.columns([2.4, 1], vertical_alignment="center")
            with hd1:
                st.markdown("#### 📈 Perbandingan Performa Model (ROC Curve)")
            with hd2:
                if st.button("Lihat Detail →", key="home_roc_detail"):
                    switch_to_page("model_performance")

            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Baseline Acak (0.50)",
                    line=dict(dash="dot", width=1.5, color="rgba(226,232,240,0.4)"),
                )
            )
            roc_palette = {"knn": COLOR_AMBER, "rf": COLOR_NON_STROKE, "xgb": COLOR_SKY}
            for m_key, cdata in charts.get("roc_curves", {}).items():
                fpr = cdata["fpr"]
                tpr = cdata["tpr"]
                step = max(1, len(fpr) // 10)
                short_name = {"knn": "KNN", "rf": "Random Forest", "xgb": "XGBoost"}[m_key]
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{short_name} (AUC {cdata['auc']:.3f})",
                        line=dict(width=3, color=roc_palette.get(m_key, COLOR_SKY)),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr[::step],
                        y=tpr[::step],
                        mode="markers",
                        showlegend=False,
                        hoverinfo="skip",
                        marker=dict(size=6, color=roc_palette.get(m_key, COLOR_SKY)),
                    )
                )
            fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            style_plotly_fig(fig_roc, height=300, show_legend=True, force_dark=True)
            st.plotly_chart(fig_roc, width="stretch", config={"displayModeBar": False})

    # ======================== BARIS KARTU 2 (3 KOLOM) ========================
    c_sum, c_trend, c_imp = st.columns([1.0, 1.15, 1.15], gap="large")

    # --- KARTU 1: Ringkasan Dataset ---
    with c_sum:
        with st.container(border=True, key="card_summary"):
            st.markdown("#### 🗄️ Ringkasan Dataset")
            st.caption("Statistik bersih setelah pembersihan `id` & 1 baris `Other`.")
            st.markdown(
                f"""
                <div class="ss-mini-stat-grid" style="margin-top:16px; padding-top:14px;">
                    <div class="ss-mini-stat-item">
                        <div style="font-size:1.1rem;">👥</div>
                        <div class="ss-mini-val">{summary['total_patients']:,}</div>
                        <div class="ss-mini-lbl">Total pasien</div>
                    </div>
                    <div class="ss-mini-stat-item">
                        <div style="font-size:1.1rem;">🩺</div>
                        <div class="ss-mini-val">{summary['stroke_cases']}</div>
                        <div class="ss-mini-lbl">Kasus ({summary['stroke_rate_pct']}%)</div>
                    </div>
                    <div class="ss-mini-stat-item">
                        <div style="font-size:1.1rem;">🧬</div>
                        <div class="ss-mini-val">10</div>
                        <div class="ss-mini-lbl">Jumlah fitur</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            s1.metric("Rata-rata Usia", f"{summary['avg_age']} thn")
            s2.metric("Rata-rata Glukosa", f"{summary['avg_glucose']} mg/dL")

    # --- KARTU 2: Analisis Tren ---
    with c_trend:
        with st.container(border=True, key="card_trend"):
            t1, t2 = st.columns([1.4, 1], vertical_alignment="center")
            with t1:
                st.markdown("#### 📉 Analisis Tren")
            with t2:
                axis_choice = st.selectbox(
                    "Sumbu",
                    options=["age_group", "glucose_group", "bmi_group"],
                    format_func=lambda x: {"age_group": "Usia", "glucose_group": "Glukosa", "bmi_group": "BMI"}[x],
                    label_visibility="collapsed",
                    key="home_trend_axis",
                )

            trend_res = query_eda(group_by=axis_choice)
            groups = trend_res.get("groups", [])
            fig_trend = go.Figure(
                data=[
                    go.Scatter(
                        x=[g["category"] for g in groups],
                        y=[g["stroke_rate_pct"] for g in groups],
                        mode="lines+markers",
                        line=dict(color=COLOR_NON_STROKE, width=3, shape="spline"),
                        marker=dict(size=8, color=COLOR_NON_STROKE),
                        fill="tozeroy",
                        fillcolor="rgba(20, 184, 166, 0.16)",
                        hovertemplate="<b>%{x}</b><br>Tingkat Stroke: %{y:.2f}%<extra></extra>",
                    )
                ]
            )
            fig_trend.update_layout(yaxis_title="Stroke (%)")
            style_plotly_fig(fig_trend, height=225, show_legend=False)
            st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})
            st.caption("Sumber: dataset rekam medis 5.109 pasien (kelompok risiko aktual).")

    # --- KARTU 3: Apa yang Memengaruhi Risiko Stroke? ---
    with c_imp:
        with st.container(border=True, key="card_importance"):
            st.markdown("#### ⚡ Apa yang Memengaruhi Risiko Stroke?")
            imp_items = _aggregate_shap_percent()
            bars_html = []
            for icon, label, pct_val in imp_items:
                bars_html.append(
                    f"""
                    <div class="ss-imp-row">
                        <div class="ss-imp-head">
                            <span>{icon} {label}</span>
                            <span>{pct_val:.1f}%</span>
                        </div>
                        <div class="ss-imp-track">
                            <div class="ss-imp-fill" style="width: {min(100.0, max(4.0, pct_val * 1.15)):.1f}%;"></div>
                        </div>
                    </div>
                    """
                )
            st.markdown("".join(bars_html), unsafe_allow_html=True)
            if st.button("Coba Simulasi →", type="primary", key="home_sim_btn"):
                st.session_state["chat_pending_prompt"] = (
                    "Bagaimana jika kadar glukosa saya turun ke 100 dan saya berhenti merokok?"
                )
                switch_to_page("assistant")
            st.caption("Kontribusi relatif global berdasarkan nilai SHAP pada model XGBoost.")

    render_footer()
