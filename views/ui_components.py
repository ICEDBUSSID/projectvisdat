"""Komponen UI bersama untuk dashboard StrokeSight dan StrokeSight Assistant."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chatbot.agent import MAX_SESSION_MESSAGES, chat, is_llm_configured
from config.brand import (
    BRAND_NAME,
    DEPLOYMENT_MODE_LABEL,
    FOOTER_DISCLAIMER,
    FOOTER_PRIMARY,
    GITHUB_REPO_URL,
    INSTITUTION_LOGO_LIGHT_PATH,
    INSTITUTION_LOGO_PATH,
    INSTITUTION_NAME,
    INSTITUTION_URL,
)
from config.fields import FIELDS_CONFIG
from src.eda_utils import get_summary
from src.evaluate import get_model_metrics

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.svg"
HERO_SKY_PATH = ASSETS_DIR / "hero_sky.svg"

# Palet konsisten untuk seluruh visualisasi Plotly
COLOR_NON_STROKE = "#14B8A6"  # Teal utama
COLOR_STROKE = "#F43F5E"      # Rose/merah lembut
COLOR_INDIGO = "#6366F1"      # Indigo aksen
COLOR_AMBER = "#F5B301"       # Kuning lembut
COLOR_SKY = "#38BDF8"         # Biru langit bercahaya (kartu gelap)


def is_dark_mode() -> bool:
    """Mengembalikan True bila pengguna mengaktifkan Mode Gelap di sidebar."""
    return bool(st.session_state.get("dark_mode", False))


def load_global_css() -> None:
    """Memuat CSS global dari assets/style.css serta penanda mode gelap jika aktif."""
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)

    if is_dark_mode():
        st.markdown('<div id="ss-dark-flag" style="display:none;"></div>', unsafe_allow_html=True)


def _file_to_data_uri(path: Path, mime: str = "image/png") -> Optional[str]:
    """Mengonversi file gambar lokal ke data URI base64 agar tajam dan portabel."""
    if not path.exists() or not path.is_file():
        return None
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def get_hero_svg_data_uri() -> Optional[str]:
    """Mengembalikan data URI untuk ilustrasi latar hero."""
    return _file_to_data_uri(HERO_SKY_PATH, mime="image/svg+xml")


def resolve_university_logo(prefer_light: bool = False) -> Optional[Path]:
    """Mengecek keberadaan file logo Universitas Teknokrat Indonesia secara aman."""
    light_path = ROOT_DIR / INSTITUTION_LOGO_LIGHT_PATH
    main_path = ROOT_DIR / INSTITUTION_LOGO_PATH
    if prefer_light and light_path.exists():
        return light_path
    if main_path.exists():
        return main_path
    if light_path.exists():
        return light_path
    return None


def render_university_logo_block(variant: str = "sidebar") -> None:
    """Merender blok logo Universitas Teknokrat Indonesia (atau placeholder rapi bila belum ada)."""
    prefer_light = variant == "sidebar" or is_dark_mode()
    logo_file = resolve_university_logo(prefer_light=prefer_light)

    if variant == "sidebar":
        if logo_file is not None:
            mime = "image/svg+xml" if logo_file.suffix.lower() == ".svg" else "image/png"
            uri = _file_to_data_uri(logo_file, mime=mime)
            img_html = (
                f'<img src="{uri}" alt="Logo {INSTITUTION_NAME}" '
                f'aria-label="Logo {INSTITUTION_NAME}" '
                f'style="width:38px; height:38px; object-fit:contain; border-radius:8px; background:rgba(255,255,255,0.9); padding:3px;" />'
            )
        else:
            img_html = (
                '<div class="ss-uni-placeholder" aria-label="Placeholder Logo Universitas Teknokrat Indonesia">'
                'UTI'
                '</div>'
            )

        st.markdown(
            f"""
            <a href="{INSTITUTION_URL}" target="_blank" style="text-decoration:none;">
                <div class="ss-uni-sidebar-card">
                    {img_html}
                    <div>
                        <div style="font-size:0.78rem; font-weight:700; line-height:1.25; color:#FFFFFF;">
                            {INSTITUTION_NAME}
                        </div>
                        <div style="font-size:0.68rem; opacity:0.78; color:#CBD5E1;">
                            Logo Universitas
                        </div>
                    </div>
                </div>
            </a>
            """,
            unsafe_allow_html=True,
        )
        return

    # Varian halaman Tentang (ukuran lebih besar)
    if logo_file is not None:
        st.image(str(logo_file), width=110, caption=INSTITUTION_NAME)
    else:
        st.markdown(
            f"""
            <div style="border: 1.5px dashed rgba(15, 157, 138, 0.55); border-radius: 16px;
                        padding: 18px; text-align: center; max-width: 260px;">
                <div style="font-weight: 700; font-size: 0.92rem;">🏛️ Logo {INSTITUTION_NAME}</div>
                <div style="font-size: 0.78rem; opacity: 0.78; margin-top: 4px;">
                    Letakkan file resmi di <code>{INSTITUTION_LOGO_PATH}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_topbar() -> None:
    """Merender top bar konsisten (kolom pencarian fungsional + pill status, dataset, notifikasi, WIB)."""
    metrics = get_model_metrics()
    summary = get_summary()
    best = metrics.get("best_model", {})
    best_name = str(best.get("name", "XGBoost")).replace("K-Nearest Neighbors (KNN)", "KNN")
    best_auc = float(best.get("roc_auc", 0.0))

    # Waktu WIB (UTC+7)
    wib_now = datetime.now(timezone(timedelta(hours=7)))
    hari_map = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
    bulan_map = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    tgl_str = f"{hari_map[wib_now.weekday()]}, {wib_now.day} {bulan_map[wib_now.month]} · {wib_now.strftime('%H:%M')} WIB"

    page_key = st.session_state.get("current_page_key", "overview")
    with st.container(key="topbar"):
        c_search, c_pills, c_bell = st.columns([1.15, 2.55, 0.38], vertical_alignment="center")
        with c_search:
            query = st.text_input(
                "Cari",
                placeholder="🔍 Cari halaman, fitur, atau istilah…",
                label_visibility="collapsed",
                key=f"topbar_search_{page_key}",
            )
        with c_pills:
            st.markdown(
                f"""
                <div class="ss-topbar-pills">
                    <span class="ss-top-pill"><span class="ss-dot-green"></span>Model aktif: {best_name} · AUC {best_auc:.2f}</span>
                    <span class="ss-top-pill">🗄️ {summary['total_patients']:,} pasien</span>
                    <span class="ss-top-pill">📅 {tgl_str}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_bell:
            with st.popover("🔔 2", help="Notifikasi & pengingat"):
                st.markdown("**🔔 Pemberitahuan StrokeSight**")
                st.info("⚕️ **Disclaimer:** Hasil prediksi bersifat edukasi & penelitian, bukan diagnosis medis.")
                st.caption(f"Model terbaik saat ini: **{best.get('name', 'XGBoost')}** (ROC-AUC {best_auc:.4f}).")

        # Hasil pencarian cepat interaktif
        q_clean = (query or "").strip().lower()
        if q_clean:
            pages_reg = st.session_state.get("_pages", {})
            search_targets = [
                ("overview", "Beranda — Ringkasan, gauge risiko, ROC, tren & faktor pengaruh", ["beranda", "home", "overview", "ringkasan"]),
                ("eda", "Eksplorasi Data — Grafik distribusi, kategori & heatmap korelasi", ["eda", "eksplorasi", "grafik", "distribusi", "korelasi", "data"]),
                ("model_performance", "Performa Model — ROC-AUC, PR-AUC, Confusion Matrix, SHAP", ["performa", "model", "roc", "auc", "shap", "smote", "knn", "random forest", "xgboost", "kalibrasi"]),
                ("prediction", "Prediksi Risiko — Form 10 field rekam medis & gaya hidup", ["prediksi", "form", "hitung", "risiko", "kalkulator"]),
                ("assistant", "Tanya Sight (Asisten AI) — Tanya hasil, what-if & edukasi stroke", ["asisten", "chat", "tanya", "sight", "what-if", "chatbot"]),
                ("about", "Tentang & Sumber Data — Metodologi, keterbatasan & institusi", ["tentang", "metodologi", "sumber", "teknokrat", "penelitian"]),
            ]
            matched_pages = [
                (pk, desc)
                for pk, desc, kws in search_targets
                if q_clean in desc.lower() or any(q_clean in kw or kw in q_clean for kw in kws)
            ]
            matched_fields = [
                (fk, fc)
                for fk, fc in FIELDS_CONFIG.items()
                if q_clean in fk.lower() or q_clean in fc["label"].lower() or q_clean in fc["help"].lower()
            ]
            with st.container(border=True):
                st.markdown(f"**Hasil pencarian untuk `{query}`:**")
                if matched_pages:
                    for pk, desc in matched_pages[:3]:
                        if pk in pages_reg:
                            st.page_link(pages_reg[pk], label=desc, icon="➡️")
                if matched_fields:
                    for fk, fc in matched_fields[:3]:
                        st.markdown(f"- **{fc['icon']} {fc['label']}** (`{fk}`): {fc['criteria']}")
                if not matched_pages and not matched_fields:
                    st.caption("Tidak ada pintasan yang cocok. Coba kata kunci seperti `glukosa`, `ROC`, `SHAP`, `prediksi`, atau `asisten`.")


def render_page_header(title_plain: str, title_highlight: str, subtitle: str) -> None:
    """Merender H1 responsif dan subjudul satu kalimat."""
    st.markdown(
        f"""
        <div style="margin: 0.2rem 0 0.9rem 0;">
            <h1 class="ss-page-title">
                {title_plain} <span class="ss-gradient-text">{title_highlight}</span>
            </h1>
            <p class="ss-page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge_html(risk_level: str, risk_percent: Optional[float] = None) -> str:
    """Mengembalikan HTML pill badge berikon untuk level risiko/status."""
    lvl = risk_level.lower()
    if "rendah" in lvl or "normal" in lvl:
        cls, icon = "ss-badge-low", "🟢"
    elif "sedang" in lvl or "pra" in lvl or "kelebihan" in lvl or "kurus" in lvl:
        cls, icon = "ss-badge-medium", "🟡"
    else:
        cls, icon = "ss-badge-high", "🔴"

    pct_txt = f" ({risk_percent:.1f}%)" if risk_percent is not None else ""
    return f'<span class="ss-badge {cls}">{icon} Risiko {risk_level}{pct_txt}</span>'


def style_plotly_fig(
    fig: go.Figure,
    height: int = 380,
    show_legend: bool = True,
    force_dark: bool = False,
) -> go.Figure:
    """Menyelaraskan tampilan chart Plotly dengan Mode Terang / Mode Gelap."""
    dark = force_dark or is_dark_mode()
    font_color = "#F1F5F9" if dark else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.16)" if dark else "rgba(15, 23, 42, 0.08)"

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=font_color),
        height=height,
        margin=dict(l=14, r=14, t=34, b=14),
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=font_color),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(font_family="Inter, sans-serif", font_size=12),
    )
    fig.update_xaxes(gridcolor=grid_color, zerolinecolor=grid_color, tickfont=dict(color=font_color))
    fig.update_yaxes(gridcolor=grid_color, zerolinecolor=grid_color, tickfont=dict(color=font_color))
    return fig


def render_footer() -> None:
    """Merender footer ringkas dengan kredit Universitas Teknokrat Indonesia."""
    st.markdown(
        f"""
        <div class="ss-footer">
            <div><strong>{FOOTER_PRIMARY}</strong> · {DEPLOYMENT_MODE_LABEL} ·
            <a href="{GITHUB_REPO_URL}" target="_blank" style="color: #0F9D8A; text-decoration: none; font-weight: 600;">Repository GitHub</a></div>
            <div style="margin-top: 4px; font-size: 0.78rem;">{FOOTER_DISCLAIMER}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def switch_to_page(page_key: str) -> None:
    """Berpindah halaman secara aman menggunakan registry st.Page."""
    pages = st.session_state.get("_pages", {})
    target = pages.get(page_key)
    if target is not None:
        st.switch_page(target)


def _get_contextual_chips(page_key: str) -> List[str]:
    """Mengembalikan 4 chip saran kontekstual sesuai halaman yang sedang dibuka."""
    mapping = {
        "prediction": [
            "Jelaskan hasil prediksi saya",
            "Bagaimana jika saya berhenti merokok?",
            "Bantu isi formulir",
            "Apa arti kadar glukosa tinggi?",
        ],
        "model_performance": [
            "Model mana yang paling bagus?",
            "Mengapa accuracy bukan metrik utama?",
            "Apa itu SHAP?",
            "Bagaimana cara kerja SMOTE?",
        ],
        "eda": [
            "Berapa persen perokok yang terkena stroke?",
            "Kelompok usia mana yang paling berisiko?",
            "Ringkas statistik dataset ini",
            "Buka halaman Prediksi",
        ],
    }
    return mapping.get(
        page_key,
        [
            "Jelaskan hasil prediksi saya",
            "Bagaimana jika saya berhenti merokok?",
            "Bantu isi formulir",
            "Apa itu SHAP?",
        ],
    )


def _render_chat_widgets(widgets: List[Dict[str, Any]], key_prefix: str) -> None:
    """Merender komponen visual kaya (kartu risiko, chart what-if, tabel) di dalam chat."""
    for idx, widget in enumerate(widgets):
        w_type = widget.get("type")
        data = widget.get("data", {})

        if w_type == "risk_card" and isinstance(data, dict):
            with st.container(border=True):
                c1, c2 = st.columns([1.1, 1.4])
                c1.metric(
                    f"Estimasi ({data.get('model_name', 'Model')})",
                    f"{data.get('risk_percent', 0):.1f}%",
                )
                c2.markdown(
                    render_risk_badge_html(
                        str(data.get("risk_level", "Rendah")),
                        float(data.get("risk_percent", 0)),
                    ),
                    unsafe_allow_html=True,
                )
                all_m = data.get("all_models_percent", {})
                if all_m:
                    st.caption(
                        f"Perbandingan: KNN {all_m.get('knn', '-')}% · "
                        f"RF {all_m.get('rf', '-')}% · XGB {all_m.get('xgb', '-')}%"
                    )

        elif w_type == "whatif_chart" and isinstance(data, dict):
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=["Sebelum", "Sesudah"],
                        y=[data.get("before_percent", 0), data.get("after_percent", 0)],
                        marker_color=[COLOR_STROKE, COLOR_NON_STROKE],
                        text=[
                            f"{data.get('before_percent', 0):.1f}%",
                            f"{data.get('after_percent', 0):.1f}%",
                        ],
                        textposition="auto",
                    )
                ]
            )
            fig.update_layout(title="Simulasi What-If (% Risiko)")
            style_plotly_fig(fig, height=210, show_legend=False)
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_wi_{idx}")

        elif w_type == "eda_chart" and isinstance(data, dict):
            groups = data.get("groups", [])
            if groups:
                df_g = pd.DataFrame(groups)
                fig = go.Figure(
                    data=[
                        go.Bar(
                            x=df_g["category"],
                            y=df_g["stroke_rate_pct"],
                            marker_color=COLOR_NON_STROKE,
                            text=[f"{v:.1f}%" for v in df_g["stroke_rate_pct"]],
                            textposition="auto",
                        )
                    ]
                )
                fig.update_layout(
                    title=f"Tingkat Stroke (%) — {data.get('group_by', '')}",
                    yaxis_title="Stroke (%)",
                )
                style_plotly_fig(fig, height=220, show_legend=False)
                st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_eda_{idx}")

        elif w_type == "metrics_table" and isinstance(data, dict):
            models = data.get("models", {})
            if models:
                rows = [
                    {
                        "Model": m["name"],
                        "ROC-AUC": m["roc_auc"],
                        "PR-AUC": m["pr_auc"],
                        "F1": m["f1"],
                        "Recall": m["recall"],
                    }
                    for m in models.values()
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        elif w_type in {"form_filled", "navigate"}:
            target_page = data.get("page", "prediction") if w_type == "navigate" else "prediction"
            btn_label = (
                f"🚀 Buka {data.get('label', 'Halaman Prediksi')}"
                if w_type == "navigate"
                else "🩺 Buka Formulir & Hitung Risiko"
            )
            if st.button(btn_label, key=f"{key_prefix}_nav_{idx}", type="primary"):
                switch_to_page(target_page)


def init_chat_state() -> None:
    """Inisialisasi state percakapan chatbot per sesi pengguna."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "chat_msg_count" not in st.session_state:
        st.session_state["chat_msg_count"] = 0
    if "chat_pending_prompt" not in st.session_state:
        st.session_state["chat_pending_prompt"] = None


def render_chat_panel(mode: str = "popover") -> None:
    """Merender panel chat Tanya Sight / StrokeSight Assistant."""
    init_chat_state()
    page_key = st.session_state.get("current_page_key", "overview")
    llm_ready = is_llm_configured()
    status_label = "Online" if llm_ready else "Online · Mode FAQ"

    col_h1, col_h2 = st.columns([4, 1.3])
    with col_h1:
        st.markdown(
            f"""
            <div>
                <div style="font-weight: 700; font-size: 0.98rem;">🧠 Tanya Sight · {BRAND_NAME}</div>
                <div style="font-size: 0.75rem; opacity: 0.8;">
                    <span class="ss-dot-green" style="margin-right:5px;"></span>{status_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_h2:
        if st.button("🗑️ Hapus", key=f"clear_chat_{mode}", help="Bersihkan riwayat percakapan"):
            st.session_state["chat_history"] = []
            st.session_state["chat_pending_prompt"] = None
            st.rerun()

    st.divider()

    msg_container = st.container(height=340 if mode == "popover" else 460, border=False)
    with msg_container:
        if not st.session_state["chat_history"]:
            with st.chat_message("assistant", avatar="🩺"):
                st.markdown(
                    "Halo! Saya **Tanya Sight** (*StrokeSight Assistant*). Saya siap membantu menjelaskan hasil "
                    "prediksi risiko, simulasi *what-if*, mengisi formulir, serta menjawab pertanyaan "
                    "tentang dataset dan model **KNN · Random Forest · XGBoost**."
                )
                if not llm_ready:
                    st.info(
                        "ℹ️ API key LLM belum diisi di secrets, sehingga asisten berjalan pada **Mode FAQ Terbatas**.",
                        icon="ℹ️",
                    )

        for i, msg in enumerate(st.session_state["chat_history"]):
            avatar = "🧑" if msg["role"] == "user" else "🩺"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    widgets = msg.get("widgets", [])
                    if widgets:
                        _render_chat_widgets(widgets, key_prefix=f"{mode}_m{i}")
                    if str(msg.get("content", "")).startswith("⚠️") and i == len(st.session_state["chat_history"]) - 1:
                        prev_user = next(
                            (m["content"] for m in reversed(st.session_state["chat_history"][:i]) if m["role"] == "user"),
                            None,
                        )
                        if prev_user and st.button("🔄 Coba lagi", key=f"retry_{mode}_{i}"):
                            st.session_state["chat_pending_prompt"] = prev_user
                            st.rerun()
                    with st.popover("📋 Salin", width="content"):
                        st.code(msg["content"], language="markdown")

    chips = _get_contextual_chips(page_key)
    st.caption("💡 Saran cepat:")
    chip_cols = st.columns(2)
    for idx, chip_text in enumerate(chips):
        with chip_cols[idx % 2]:
            if st.button(
                chip_text,
                key=f"chip_{mode}_{page_key}_{idx}",
                width="stretch",
            ):
                st.session_state["chat_pending_prompt"] = chip_text

    user_input = st.chat_input(
        "Tanyakan hasil risiko, simulasi, data, atau isi form...",
        key=f"chat_input_{mode}",
    )

    prompt_to_send = user_input or st.session_state.pop("chat_pending_prompt", None)

    if prompt_to_send:
        if st.session_state["chat_msg_count"] >= MAX_SESSION_MESSAGES:
            st.warning(
                f"Batas {MAX_SESSION_MESSAGES} pesan per sesi tercapai untuk menjaga kuota layanan publik. "
                "Klik **Hapus** atau muat ulang halaman untuk memulai sesi baru."
            )
        else:
            st.session_state["chat_msg_count"] += 1
            st.session_state["chat_history"].append(
                {"role": "user", "content": prompt_to_send}
            )

            context = {
                "current_page": page_key,
                "last_prediction": st.session_state.get("last_prediction"),
                "patient_form": st.session_state.get("patient_form"),
            }

            with msg_container:
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(prompt_to_send)

                with st.chat_message("assistant", avatar="🩺"):
                    with st.spinner("Menyusun jawaban..."):
                        res = chat(
                            pesan=prompt_to_send,
                            riwayat=st.session_state["chat_history"][:-1],
                            konteks=context,
                        )
                        full_reply = st.write_stream(res["stream"])

                    executor = res["executor"]
                    if executor.pending_form_data:
                        st.session_state["patient_form"] = executor.pending_form_data
                        st.session_state["_sync_form_widgets"] = True

                    if executor.ui_widgets:
                        _render_chat_widgets(
                            executor.ui_widgets,
                            key_prefix=f"{mode}_new_{len(st.session_state['chat_history'])}",
                        )

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": str(full_reply),
                    "widgets": executor.ui_widgets,
                }
            )
            if not user_input:
                st.rerun()

    st.caption("⚠️ Asisten AI bukan pengganti tenaga medis.")
