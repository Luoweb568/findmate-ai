"""FindMate AI - entry point. Run with:  streamlit run app.py"""
import os

import streamlit as st

from config import APP_NAME, DEFAULT_THRESHOLD
from database import db
from frontend import pages, ui

st.set_page_config(page_title=f"{APP_NAME} - Lost & Found", page_icon="🔍", layout="wide")
db.init_db()  # creates folders + tables on first run

# 每日自动备份一次（保留最近 7 份）；测试环境跳过，备份失败不阻断启动。
if not os.getenv("PYTEST_CURRENT_TEST"):
    try:
        from utils import maintenance

        maintenance.daily_backup_if_due()
    except Exception:  # noqa: BLE001 - 备份异常不能影响应用启动
        pass

ui.inject_css()

NAV = {
    "📊  Dashboard": pages.dashboard,
    "🔎  Report Lost Item": lambda: pages.report_page("lost"),
    "📦  Report Found Item": lambda: pages.report_page("found"),
    "✨  Match Results": pages.match_results,
    "🧠  Smart Search": pages.smart_search,
    "🗂️  Manage Reports": pages.manage_reports,
    "🛡️  Admin Dashboard": pages.admin_dashboard,
}

with st.sidebar:
    ui.logo()
    choice = st.radio("Navigation", list(NAV), label_visibility="collapsed")
    st.divider()
    ui.sidebar_settings_header()
    st.slider("Matching threshold", 0.30, 0.95, DEFAULT_THRESHOLD, 0.05, key="threshold",
              help="Minimum similarity for a pair to be shown as a potential match. "
                   "Lower = more (noisier) matches, higher = fewer, stricter matches.")
    ui.sidebar_footer()

NAV[choice]()
