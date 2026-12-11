"""Komponen UI bersama untuk dashboard dan StrokeSight Assistant."""

from __future__ import annotations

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
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.svg"

# Palet konsisten untuk seluruh visualisasi Plotly
COLOR_NON_STROKE = "#14B8A6"  # Teal lembut
COLOR_STROKE = "#F43F5E"      # Rose/merah lembut
COLOR_INDIGO = "#6366F1"      # Indigo aksen
COLOR_AMBER = "#F59E0B"       # Kuning lembut


def load_global_css() -> None:
    """Memuat CSS global dari assets/style.css sekali per render."""
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_page_header(title_plain: str, title_highlight: str, subtitle: str) -> None:
    """Merender H1 responsif dengan aksen gradient dan subjudul satu kalimat."""
    st.markdown(
        f"""
        <div style="margin-bottom: 1.1rem;">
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


def style_plotly_fig(fig: go.Figure, height: int = 380, show_legend: bool = True) -> go.Figure:
    """Menyelaraskan tampilan chart Plotly dengan tema kaca terang/gelap."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=16, r=16, t=36, b=16),
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(font_family="Inter, sans-serif", font_size=12),
    )
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.2)",
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.2)",
    )
    return fig


def render_footer() -> None:
    """Merender footer ringkas pada setiap halaman."""
    st.markdown(
        f"""
        <div class="ss-footer">
            <div><strong>{FOOTER_PRIMARY}</strong> · {DEPLOYMENT_MODE_LABEL} ·
            <a href="{GITHUB_REPO_URL}" target="_blank" style="color: #14B8A6; text-decoration: none;">Repository GitHub</a></div>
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
                            marker_color=COLOR_INDIGO,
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
    """Merender panel chat StrokeSight Assistant (dipakai oleh FAB melayang & halaman Asisten)."""
    init_chat_state()
    page_key = st.session_state.get("current_page_key", "overview")
    llm_ready = is_llm_configured()
    status_label = "Online" if llm_ready else "Online · Mode FAQ"

    # Header panel chat
    col_h1, col_h2 = st.columns([4, 1.3])
    with col_h1:
        st.markdown(
            f"""
            <div class="ss-chat-header" style="border-bottom: none; margin-bottom: 0; padding-bottom: 0;">
                <div>
                    <div style="font-weight: 700; font-size: 0.98rem;">🧠 {BRAND_NAME} Assistant</div>
                    <div style="font-size: 0.75rem; opacity: 0.8;">
                        <span class="ss-status-dot"></span>{status_label}
                    </div>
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

    # Kontainer riwayat pesan
    msg_container = st.container(height=360 if mode == "popover" else 470, border=False)
    with msg_container:
        if not st.session_state["chat_history"]:
            with st.chat_message("assistant", avatar="🩺"):
                st.markdown(
                    "Halo! Saya **StrokeSight Assistant**. Saya siap membantu menjelaskan hasil "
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

    # Chip saran kontekstual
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

    # Input pesan pengguna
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
