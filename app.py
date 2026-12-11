"""Titik masuk utama (entry point) website publik StrokeSight berbasis Streamlit."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

# Pastikan root proyek tersedia pada sys.path di lingkungan cloud maupun lokal
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.brand import BRAND_NAME, META_DESCRIPTION, TAB_TITLE  # noqa: E402
from src.predict import load_models  # noqa: E402
from views import (  # noqa: E402
    about,
    assistant,
    eda,
    model_performance,
    overview,
    prediction,
)
from views.ui_components import (  # noqa: E402
    LOGO_PATH,
    load_global_css,
    render_chat_panel,
)

# 1. Konfigurasi halaman (harus dipanggil pertama)
st.set_page_config(
    page_title=TAB_TITLE,
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🩺",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": f"**{BRAND_NAME}** — {META_DESCRIPTION}",
    },
)

# 2. Muat tema & desain glassmorphism/aurora
load_global_css()

# 3. Tampilkan logo di sidebar
if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH))

# 4. Pastikan model siap (cached; bila /models kosong akan otomatis melatih sekali)
if not (ROOT_DIR / "models" / "metrics.json").exists():
    with st.spinner("Menyiapkan model Machine Learning untuk pertama kali... Mohon tunggu sebentar."):
        load_models()
else:
    load_models()


def _wrap_page(page_key: str, render_fn):
    """Membungkus fungsi render halaman dan mencatat halaman aktif untuk konteks chatbot."""
    def _runner():
        st.session_state["current_page_key"] = page_key
        render_fn()
    return _runner


# 5. Registrasi multi-halaman via st.navigation + st.Page dengan url_path unik
page_overview = st.Page(_wrap_page("overview", overview.render), title="Overview", icon="🏠", url_path="overview", default=True)
page_eda = st.Page(_wrap_page("eda", eda.render), title="Eksplorasi Data", icon="📊", url_path="eksplorasi-data")
page_perf = st.Page(_wrap_page("model_performance", model_performance.render), title="Performa Model", icon="📈", url_path="performa-model")
page_pred = st.Page(_wrap_page("prediction", prediction.render), title="Prediksi Risiko", icon="🩺", url_path="prediksi-risiko")
page_asst = st.Page(_wrap_page("assistant", assistant.render), title="Asisten", icon="💬", url_path="asisten")
page_about = st.Page(_wrap_page("about", about.render), title="Tentang", icon="ℹ️", url_path="tentang")

st.session_state["_pages"] = {
    "overview": page_overview,
    "eda": page_eda,
    "model_performance": page_perf,
    "prediction": page_pred,
    "assistant": page_asst,
    "about": page_about,
}

# Pintasan di sidebar (cadangan navigasi cepat ke chatbot)
with st.sidebar:
    st.caption("Dashboard Analisis & Prediksi Risiko Stroke")
    if st.button("💬 Buka Chat Asisten", width="stretch", key="sidebar_chat_shortcut"):
        st.switch_page(page_asst)

nav = st.navigation(
    {
        "Utama": [page_overview, page_pred],
        "Analisis & Model": [page_eda, page_perf],
        "Bantuan & Info": [page_asst, page_about],
    }
)
nav.run()

# 6. Tombol chatbot melayang di kanan bawah pada SEMUA halaman (kecuali halaman Asisten penuh)
if st.session_state.get("current_page_key") != "assistant":
    with st.container(key="chat_fab"):
        with st.popover("💬", help="Buka StrokeSight Assistant"):
            render_chat_panel(mode="popover")
