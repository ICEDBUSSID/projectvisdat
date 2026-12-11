"""Halaman Prediksi Risiko — Fitur utama dengan form 10 field, validasi, gauge & SHAP."""

from __future__ import annotations

from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

from config.fields import (
    DEFAULT_PATIENT_DATA,
    FIELDS_CONFIG,
    PATIENT_PRESETS,
    get_bmi_status,
    get_fields_markdown_summary,
    get_glucose_status,
)
from src.evaluate import get_model_metrics
from src.predict import predict_risk
from views.ui_components import (
    COLOR_AMBER,
    COLOR_INDIGO,
    COLOR_NON_STROKE,
    COLOR_STROKE,
    render_footer,
    render_page_header,
    render_risk_badge_html,
    render_topbar,
    style_plotly_fig,
    switch_to_page,
)

MODEL_OPTIONS = {
    "all": "Bandingkan Semua (Rekomendasi: Model Terbaik)",
    "xgb": "XGBoost",
    "rf": "Random Forest",
    "knn": "K-Nearest Neighbors (KNN)",
}


def _init_form_state() -> None:
    """Menginisialisasi state form dan menyinkronkan nilai ke widget bila diminta."""
    if "patient_form" not in st.session_state:
        st.session_state["patient_form"] = dict(DEFAULT_PATIENT_DATA)
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = "all"
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    need_sync = st.session_state.pop("_sync_form_widgets", False) or "w_gender" not in st.session_state
    if need_sync:
        data = st.session_state["patient_form"]
        st.session_state["w_gender"] = data["gender"]
        st.session_state["w_age_slider"] = int(round(float(data["age"])))
        st.session_state["w_age_num"] = float(data["age"])
        st.session_state["w_ever_married"] = data["ever_married"]
        st.session_state["w_Residence_type"] = data["Residence_type"]
        st.session_state["w_work_type"] = data["work_type"]
        st.session_state["w_hypertension"] = int(data["hypertension"])
        st.session_state["w_heart_disease"] = int(data["heart_disease"])
        st.session_state["w_avg_glucose_level"] = float(data["avg_glucose_level"])
        st.session_state["w_bmi"] = float(data["bmi"])
        st.session_state["w_smoking_status"] = data["smoking_status"]
        if "w_height_cm" not in st.session_state:
            st.session_state["w_height_cm"] = 165.0
        if "w_weight_kg" not in st.session_state:
            st.session_state["w_weight_kg"] = round(float(data["bmi"]) * (1.65**2), 1)
        st.session_state["w_model"] = st.session_state.get("selected_model", "all")


def _apply_preset(preset_data: Dict[str, Any]) -> None:
    """Menerapkan data preset contoh ke session_state lalu menyinkronkan widget."""
    st.session_state["patient_form"] = dict(preset_data)
    st.session_state["w_weight_kg"] = round(
        float(preset_data["bmi"]) * ((st.session_state.get("w_height_cm", 165.0) / 100.0) ** 2),
        1,
    )
    st.session_state["_sync_form_widgets"] = True
    st.rerun()


def _render_badge_line(label: str, level: str, icon: str) -> None:
    cls_map = {"low": "ss-badge-low", "medium": "ss-badge-medium", "high": "ss-badge-high"}
    cls = cls_map.get(level, "ss-badge-medium")
    st.markdown(
        f'<span class="ss-badge {cls}">{icon} {label}</span>',
        unsafe_allow_html=True,
    )


def render() -> None:
    _init_form_state()
    render_topbar()

    render_page_header(
        "Prediksi",
        "Risiko Stroke",
        "Masukkan data medis dan gaya hidup untuk memperkirakan persentase risiko stroke.",
    )

    # Panel Panduan Pengisian
    with st.expander("📖 Panduan Pengisian & Kriteria Semua Field", expanded=False):
        st.markdown(get_fields_markdown_summary())

    # Tombol Preset Contoh Data & Reset
    with st.container(border=True):
        st.markdown("**⚡ Isi Contoh Data Cepat (Preset) atau Reset:**")
        p_cols = st.columns([1.2, 1.3, 1.3, 0.8])
        preset_names = list(PATIENT_PRESETS.keys())
        for idx, pname in enumerate(preset_names):
            with p_cols[idx]:
                if st.button(
                    pname,
                    key=f"preset_{idx}",
                    help=PATIENT_PRESETS[pname]["description"],
                    width="stretch",
                ):
                    _apply_preset(PATIENT_PRESETS[pname]["data"])
        with p_cols[3]:
            if st.button("🔄 Reset", key="reset_form_btn", width="stretch"):
                st.session_state["last_prediction"] = None
                _apply_preset(DEFAULT_PATIENT_DATA)

    col_form, col_res = st.columns([1.15, 1.0], gap="large")

    # ======================== KOLOM KIRI: FORM INPUT ========================
    with col_form:
        with st.form("stroke_prediction_form", border=False):
            # --- A. Data Demografis ---
            with st.container(border=True):
                st.markdown("#### A. Data Demografis")

                cfg_g = FIELDS_CONFIG["gender"]
                gender_val = st.selectbox(
                    f"{cfg_g['icon']} {cfg_g['label']}",
                    options=list(cfg_g["options"].keys()),
                    format_func=lambda k: cfg_g["options"][k],
                    help=cfg_g["help"],
                    key="w_gender",
                )
                st.caption(cfg_g["helper"])

                cfg_age = FIELDS_CONFIG["age"]
                c_age1, c_age2 = st.columns([1.6, 1])
                with c_age1:
                    age_slider = st.slider(
                        f"{cfg_age['icon']} {cfg_age['label']} (Slider)",
                        min_value=int(cfg_age["min"]),
                        max_value=int(cfg_age["max"]),
                        step=1,
                        help=cfg_age["help"],
                        key="w_age_slider",
                    )
                with c_age2:
                    age_num = st.number_input(
                        "Angka Usia",
                        min_value=float(cfg_age["min"]),
                        max_value=float(cfg_age["max"]),
                        step=1.0,
                        help="Anda dapat mengetik angka usia langsung atau menggeser slider di kiri.",
                        key="w_age_num",
                    )
                st.caption(cfg_age["helper"])

                c_dem1, c_dem2 = st.columns(2)
                with c_dem1:
                    cfg_m = FIELDS_CONFIG["ever_married"]
                    married_val = st.selectbox(
                        f"{cfg_m['icon']} {cfg_m['label']}",
                        options=list(cfg_m["options"].keys()),
                        format_func=lambda k: cfg_m["options"][k],
                        help=cfg_m["help"],
                        key="w_ever_married",
                    )
                    st.caption(cfg_m["helper"])

                with c_dem2:
                    cfg_r = FIELDS_CONFIG["Residence_type"]
                    residence_val = st.selectbox(
                        f"{cfg_r['icon']} {cfg_r['label']}",
                        options=list(cfg_r["options"].keys()),
                        format_func=lambda k: cfg_r["options"][k],
                        help=cfg_r["help"],
                        key="w_Residence_type",
                    )
                    st.caption(cfg_r["helper"])

                cfg_w = FIELDS_CONFIG["work_type"]
                work_val = st.selectbox(
                    f"{cfg_w['icon']} {cfg_w['label']}",
                    options=list(cfg_w["options"].keys()),
                    format_func=lambda k: cfg_w["options"][k],
                    help=cfg_w["help"],
                    key="w_work_type",
                )
                st.caption(cfg_w["helper"])

            # --- B. Rekam Medis ---
            with st.container(border=True):
                st.markdown("#### B. Rekam Medis")

                c_med1, c_med2 = st.columns(2)
                with c_med1:
                    cfg_hyp = FIELDS_CONFIG["hypertension"]
                    hyp_val = st.radio(
                        f"{cfg_hyp['icon']} {cfg_hyp['label']}",
                        options=[0, 1],
                        format_func=lambda k: cfg_hyp["options"][k],
                        help=cfg_hyp["help"],
                        horizontal=True,
                        key="w_hypertension",
                    )
                    st.caption(cfg_hyp["helper"])

                with c_med2:
                    cfg_hd = FIELDS_CONFIG["heart_disease"]
                    hd_val = st.radio(
                        f"{cfg_hd['icon']} {cfg_hd['label']}",
                        options=[0, 1],
                        format_func=lambda k: cfg_hd["options"][k],
                        help=cfg_hd["help"],
                        horizontal=True,
                        key="w_heart_disease",
                    )
                    st.caption(cfg_hd["helper"])

                cfg_glu = FIELDS_CONFIG["avg_glucose_level"]
                glu_val = st.number_input(
                    f"{cfg_glu['icon']} {cfg_glu['label']}",
                    min_value=float(cfg_glu["min"]),
                    max_value=float(cfg_glu["max"]),
                    step=float(cfg_glu["step"]),
                    help=cfg_glu["help"],
                    key="w_avg_glucose_level",
                )
                g_lbl, g_lvl, g_ico = get_glucose_status(float(glu_val))
                _render_badge_line(f"Status Glukosa: {g_lbl}", g_lvl, g_ico)
                st.caption(cfg_glu["helper"])

                cfg_bmi = FIELDS_CONFIG["bmi"]
                st.markdown(f"**{cfg_bmi['icon']} {cfg_bmi['label']}**")
                use_calc = st.toggle(
                    "🧮 Hitung BMI otomatis dari Tinggi (cm) & Berat (kg)",
                    value=False,
                    help="Aktifkan untuk menghitung BMI otomatis dari tinggi dan berat badan saat tombol Hitung Risiko ditekan.",
                    key="w_bmi_calc_mode",
                )
                tab_direct, tab_calc = st.tabs(["Isi BMI Langsung", "Tinggi & Berat Badan"])
                with tab_direct:
                    bmi_direct = st.number_input(
                        "Nilai BMI (kg/m²)",
                        min_value=float(cfg_bmi["min"]),
                        max_value=float(cfg_bmi["max"]),
                        step=float(cfg_bmi["step"]),
                        help=cfg_bmi["help"],
                        key="w_bmi",
                    )
                with tab_calc:
                    cb1, cb2 = st.columns(2)
                    with cb1:
                        height_cm = st.number_input(
                            "Tinggi Badan (cm)",
                            min_value=80.0,
                            max_value=230.0,
                            step=1.0,
                            key="w_height_cm",
                        )
                    with cb2:
                        weight_kg = st.number_input(
                            "Berat Badan (kg)",
                            min_value=15.0,
                            max_value=250.0,
                            step=0.5,
                            key="w_weight_kg",
                        )
                    st.caption("Jika toggle kalkulator aktif, BMI = Berat (kg) / (Tinggi (m))² dihitung otomatis.")

                active_bmi = (
                    round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 1)
                    if use_calc and height_cm > 0
                    else float(bmi_direct)
                )
                if 10.0 <= active_bmi <= 70.0:
                    b_lbl, b_lvl, b_ico = get_bmi_status(active_bmi)
                    _render_badge_line(f"Status BMI ({active_bmi:.1f}): {b_lbl}", b_lvl, b_ico)
                else:
                    _render_badge_line(
                        f"BMI hasil hitungan ({active_bmi:.1f}) di luar rentang 10–70 kg/m²",
                        "high",
                        "⚠️",
                    )
                st.caption(cfg_bmi["helper"])

            # --- C. Gaya Hidup & Model ---
            with st.container(border=True):
                st.markdown("#### C. Gaya Hidup & Pilihan Model")
                cfg_smk = FIELDS_CONFIG["smoking_status"]
                smoking_val = st.selectbox(
                    f"{cfg_smk['icon']} {cfg_smk['label']}",
                    options=list(cfg_smk["options"].keys()),
                    format_func=lambda k: cfg_smk["options"][k],
                    help=cfg_smk["help"],
                    key="w_smoking_status",
                )
                st.caption(cfg_smk["helper"])

                selected_model = st.selectbox(
                    "🤖 Pilih Model Prediksi",
                    options=list(MODEL_OPTIONS.keys()),
                    format_func=lambda k: MODEL_OPTIONS[k],
                    help="Pilih 'Bandingkan Semua' untuk memakai model terbaik sekaligus melihat perbandingan ketiganya.",
                    key="w_model",
                )

            submitted = st.form_submit_button(
                "🔍 Hitung Risiko",
                type="primary",
                width="stretch",
            )

        if submitted:
            # Tentukan usia final bila slider atau input angka diubah
            prev_age = float(st.session_state["patient_form"]["age"])
            if abs(float(age_num) - prev_age) > 1e-6:
                final_age = float(age_num)
            elif abs(float(age_slider) - prev_age) > 1e-6:
                final_age = float(age_slider)
            else:
                final_age = float(age_num)

            final_bmi = (
                round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 1)
                if use_calc
                else float(bmi_direct)
            )

            candidate_data = {
                "gender": gender_val,
                "age": final_age,
                "hypertension": int(hyp_val),
                "heart_disease": int(hd_val),
                "ever_married": married_val,
                "work_type": work_val,
                "Residence_type": residence_val,
                "avg_glucose_level": float(glu_val),
                "bmi": final_bmi,
                "smoking_status": smoking_val,
            }

            try:
                with st.spinner("Menghitung probabilitas risiko dan faktor SHAP..."):
                    result = predict_risk(candidate_data, model=selected_model)
                st.session_state["patient_form"] = result["patient_data"]
                st.session_state["selected_model"] = selected_model
                st.session_state["last_prediction"] = result
                st.session_state["_sync_form_widgets"] = True
                st.rerun()
            except ValueError as err:
                st.error(f"Validasi input gagal: {err}")
            except Exception:
                st.error(
                    "Terjadi kendala saat menghitung prediksi. Pastikan seluruh nilai berada "
                    "dalam rentang valid lalu coba lagi."
                )

    # ======================== KOLOM KANAN: HASIL PREDIKSI ========================
    with col_res:
        pred = st.session_state.get("last_prediction")
        if not pred:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="ss-empty-state">
                        <div class="ss-empty-icon">🩺</div>
                        <h3 style="margin-bottom: 6px;">Belum Ada Hasil Prediksi</h3>
                        <p style="opacity: 0.78; margin: 0;">
                            Isi formulir data demografis, rekam medis, dan gaya hidup di sebelah kiri
                            (atau pilih salah satu <b>Contoh Data</b>), lalu klik <b>Hitung Risiko</b>.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            metrics = get_model_metrics()
            best_key = metrics.get("best_model", {}).get("key", "xgb")

            with st.container(border=True):
                st.markdown("#### 📊 Hasil Estimasi Risiko Stroke")
                pct = float(pred["risk_percent"])
                lvl = str(pred["risk_level"])

                # Gauge setengah lingkaran halus
                bar_color = (
                    "#22C55E" if lvl == "Rendah" else ("#F59E0B" if lvl == "Sedang" else "#EF4444")
                )
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=pct,
                        number={"suffix": "%", "font": {"size": 44, "family": "Plus Jakarta Sans"}},
                        title={"text": f"Model Aktif: {pred['model_name']}", "font": {"size": 14}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1},
                            "bar": {"color": bar_color, "thickness": 0.28},
                            "bgcolor": "rgba(148,163,184,0.12)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 5], "color": "rgba(34, 197, 94, 0.20)"},
                                {"range": [5, 18], "color": "rgba(245, 158, 11, 0.20)"},
                                {"range": [18, 100], "color": "rgba(239, 68, 68, 0.20)"},
                            ],
                            "threshold": {
                                "line": {"color": bar_color, "width": 3},
                                "thickness": 0.78,
                                "value": pct,
                            },
                        },
                    )
                )
                style_plotly_fig(fig_gauge, height=260, show_legend=False)
                st.plotly_chart(fig_gauge, width="stretch")

                st.markdown(
                    f"<div style='text-align:center; margin-bottom: 10px;'>"
                    f"{render_risk_badge_html(lvl, pct)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Acuan tingkat risiko terkalibrasi (base rate populasi dataset ~4,9%): "
                    "Rendah < 5% · Sedang 5–17,9% · Tinggi ≥ 18%."
                )

            # Perbandingan Probabilitas Ketiga Model
            with st.container(border=True):
                st.markdown("#### 🤖 Perbandingan Probabilitas 3 Model")
                all_pct = pred["all_models_percent"]
                labels = [
                    "KNN",
                    "Random Forest",
                    "XGBoost" + (" ⭐" if best_key == "xgb" else ""),
                ]
                vals = [all_pct["knn"], all_pct["rf"], all_pct["xgb"]]
                fig_cmp = go.Figure(
                    data=[
                        go.Bar(
                            x=labels,
                            y=vals,
                            marker_color=[COLOR_AMBER, COLOR_NON_STROKE, COLOR_INDIGO],
                            text=[f"{v:.1f}%" for v in vals],
                            textposition="auto",
                        )
                    ]
                )
                fig_cmp.update_layout(yaxis_title="Risiko (%)", yaxis_range=[0, max(35, max(vals) + 8)])
                style_plotly_fig(fig_cmp, height=230, show_legend=False)
                st.plotly_chart(fig_cmp, width="stretch")

            # Faktor Paling Berpengaruh (SHAP)
            with st.container(border=True):
                st.markdown("#### 🔍 Faktor yang Paling Berpengaruh pada Hasil Ini")
                for factor in pred["top_factors"]:
                    arrow = "🔺" if factor["direction"] == "meningkatkan" else (
                        "🔹" if factor["direction"] == "menurunkan" else "▪️"
                    )
                    st.markdown(
                        f"{arrow} **{factor['label']}** (`{factor['value_display']}`)  \n"
                        f"<span style='font-size:0.86rem; opacity:0.85;'>{factor['explanation']}</span>",
                        unsafe_allow_html=True,
                    )

            # CTA ke Chatbot + Disclaimer
            if st.button(
                "💬 Tanya Asisten tentang hasil ini",
                type="primary",
                width="stretch",
            ):
                st.session_state["chat_pending_prompt"] = (
                    "Jelaskan hasil prediksi risiko stroke saya saat ini dan faktor yang paling memengaruhinya."
                )
                switch_to_page("assistant")

            st.info(
                "⚕️ **Disclaimer:** Hasil ini bukan diagnosis medis, hanya alat bantu edukasi "
                "dan penelitian. Konsultasikan dengan tenaga medis untuk evaluasi kesehatan Anda."
            )

    render_footer()
