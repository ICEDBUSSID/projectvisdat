"""Halaman Eksplorasi Data (EDA) interaktif dengan filter dan visualisasi Plotly."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.eda_utils import apply_eda_filters, load_eda_dataframe
from views.ui_components import (
    COLOR_INDIGO,
    COLOR_NON_STROKE,
    COLOR_STROKE,
    render_footer,
    render_page_header,
    render_topbar,
    style_plotly_fig,
)

CATEGORY_LABELS = {
    "gender": "Jenis Kelamin",
    "hypertension": "Riwayat Hipertensi (0 = Tidak, 1 = Ya)",
    "heart_disease": "Riwayat Penyakit Jantung (0 = Tidak, 1 = Ya)",
    "ever_married": "Status Pernikahan",
    "work_type": "Jenis Pekerjaan",
    "Residence_type": "Tipe Tempat Tinggal",
    "smoking_status": "Status Merokok",
}


def render() -> None:
    render_topbar()
    render_page_header(
        "Eksplorasi",
        "Data (EDA)",
        "Pahami distribusi pasien, ketidakseimbangan kelas, dan pola risiko di balik prediksi.",
    )

    df_all = load_eda_dataframe()

    # Panel Filter Interaktif
    with st.container(border=True):
        st.markdown("#### 🎛️ Filter Interaktif")
        f1, f2, f3, f4 = st.columns([1.5, 1, 1, 1.2])
        with f1:
            age_range = st.slider(
                "Rentang Usia (Tahun)",
                min_value=0,
                max_value=82,
                value=(0, 82),
            )
        with f2:
            gender_opt = st.selectbox("Jenis Kelamin", ["Semua", "Male", "Female"])
        with f3:
            hyp_opt = st.selectbox(
                "Hipertensi",
                ["Semua", "Ya (1)", "Tidak (0)"],
            )
        with f4:
            smoke_opt = st.multiselect(
                "Status Merokok",
                options=["never smoked", "formerly smoked", "smokes", "Unknown"],
                default=[],
                placeholder="Semua status merokok",
            )

    filters = {
        "age_min": age_range[0],
        "age_max": age_range[1],
        "gender": gender_opt,
        "hypertension": 1 if hyp_opt == "Ya (1)" else (0 if hyp_opt == "Tidak (0)" else "Semua"),
        "smoking_status": smoke_opt,
    }
    df = apply_eda_filters(df_all, filters)

    if df.empty:
        st.warning("Tidak ada pasien yang cocok dengan kombinasi filter saat ini. Longgarkan filter untuk melihat grafik.")
        render_footer()
        return

    # KPI ringkas hasil filter
    m1, m2, m3, m4 = st.columns(4)
    stroke_n = int((df["stroke"] == 1).sum())
    stroke_pct = round(stroke_n / len(df) * 100, 2)
    m1.metric("Pasien Terfilter", f"{len(df):,}")
    m2.metric("Kasus Stroke", f"{stroke_n:,}", delta=f"{stroke_pct}%", delta_color="off")
    m3.metric("Rata-rata Usia", f"{df['age'].mean():.1f} thn")
    m4.metric("Rata-rata Glukosa", f"{df['avg_glucose_level'].mean():.1f} mg/dL")

    # Baris 1: Donut Target + Histogram Usia
    col_a, col_b = st.columns([1, 1.4])
    with col_a:
        with st.container(border=True):
            st.markdown("#### 🍩 Distribusi Target (`stroke`)")
            counts = df["stroke_label"].value_counts()
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=counts.index.tolist(),
                        values=counts.values.tolist(),
                        hole=0.58,
                        marker=dict(
                            colors=[
                                COLOR_NON_STROKE if lbl == "Tidak Stroke" else COLOR_STROKE
                                for lbl in counts.index
                            ]
                        ),
                        textinfo="label+percent",
                    )
                ]
            )
            style_plotly_fig(fig_donut, height=340, show_legend=False)
            st.plotly_chart(fig_donut, width="stretch")
            st.caption(
                f"Data sangat tidak seimbang ({stroke_pct}% positif stroke), sehingga training "
                "membutuhkan SMOTE / pembobotan kelas dan evaluasi berbasis ROC-AUC & PR-AUC."
            )

    with col_b:
        with st.container(border=True):
            st.markdown("#### 📈 Distribusi Fitur Numerik (Stroke vs Non-Stroke)")
            num_choice = st.radio(
                "Pilih Fitur Numerik",
                options=["age", "avg_glucose_level", "bmi"],
                format_func=lambda x: {
                    "age": "Usia (Tahun)",
                    "avg_glucose_level": "Kadar Glukosa (mg/dL)",
                    "bmi": "Indeks Massa Tubuh (BMI)",
                }[x],
                horizontal=True,
                label_visibility="collapsed",
            )
            plot_df = df.dropna(subset=[num_choice])
            fig_hist = px.histogram(
                plot_df,
                x=num_choice,
                color="stroke_label",
                barmode="overlay",
                nbins=32,
                opacity=0.68,
                color_discrete_map={
                    "Tidak Stroke": COLOR_NON_STROKE,
                    "Stroke": COLOR_STROKE,
                },
                labels={"stroke_label": "Status"},
            )
            style_plotly_fig(fig_hist, height=300)
            st.plotly_chart(fig_hist, width="stretch")
            if num_choice == "age":
                st.caption("Kasus stroke terkonsentrasi tajam pada kelompok usia di atas 55 tahun.")
            elif num_choice == "avg_glucose_level":
                st.caption("Kadar glukosa tinggi (>126 mg/dL) menunjukkan proporsi kasus stroke yang lebih besar.")
            else:
                st.caption("Sebagian besar pasien berada di rentang BMI 22–34 kg/m² (201 nilai BMI kosong diimputasi saat training).")

    # Baris 2: Tingkat Stroke per Kategori + Heatmap Korelasi
    col_c, col_d = st.columns([1.25, 1])
    with col_c:
        with st.container(border=True):
            st.markdown("#### 📊 Tingkat Kejadian Stroke (%) per Kategori")
            cat_col = st.selectbox(
                "Pilih Variabel Kategori",
                options=list(CATEGORY_LABELS.keys()),
                format_func=lambda k: CATEGORY_LABELS[k],
            )
            grouped = (
                df.groupby(cat_col, dropna=False)["stroke"]
                .agg(["count", "sum", "mean"])
                .reset_index()
            )
            grouped["rate_pct"] = (grouped["mean"] * 100).round(2)
            grouped[cat_col] = grouped[cat_col].astype(str)
            grouped = grouped.sort_values("rate_pct", ascending=True)

            fig_bar = go.Figure(
                data=[
                    go.Bar(
                        y=grouped[cat_col],
                        x=grouped["rate_pct"],
                        orientation="h",
                        marker_color=COLOR_INDIGO,
                        text=[f"{r:.1f}% ({int(s)}/{int(c)})" for r, s, c in zip(grouped["rate_pct"], grouped["sum"], grouped["count"])],
                        textposition="auto",
                    )
                ]
            )
            fig_bar.update_layout(xaxis_title="Persentase Stroke (%)")
            style_plotly_fig(fig_bar, height=340, show_legend=False)
            st.plotly_chart(fig_bar, width="stretch")
            top_cat = grouped.iloc[-1]
            st.caption(
                f"Kategori dengan tingkat stroke tertinggi pada filter ini adalah **{top_cat[cat_col]}** "
                f"sebesar **{top_cat['rate_pct']:.2f}%**."
            )

    with col_d:
        with st.container(border=True):
            st.markdown("#### 🔥 Heatmap Korelasi Fitur Numerik & Klinis")
            corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
            corr_mat = df[corr_cols].corr().round(2)
            fig_heat = px.imshow(
                corr_mat,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=[
                    [0.0, "#0F766E"],
                    [0.5, "#1E293B" if False else "#94A3B8"],
                    [1.0, "#F43F5E"],
                ],
                zmin=-0.4,
                zmax=1.0,
            )
            style_plotly_fig(fig_heat, height=380, show_legend=False)
            st.plotly_chart(fig_heat, width="stretch")
            st.caption(
                "Usia memiliki korelasi positif paling kuat dengan stroke, diikuti hipertensi, penyakit jantung, dan glukosa."
            )

    render_footer()
