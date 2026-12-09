#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Harmonic Master — Streamlit 版入口。

算法与绘图逻辑全部复用同目录 app.py（模块级不会启动 Gradio，
launch_gradio 仅在 __main__ 或显式调用时才运行）。

本地运行：  streamlit run streamlit_app.py
Streamlit Cloud 入口文件：streamlit_app.py
"""
from __future__ import annotations

import streamlit as st

from app import PRESETS, run_once

PERIODS = ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"]
INTERVALS = ["5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]
SL_MODES = ["legacy", "pointD", "tight", "atr"]

st.set_page_config(page_title="Harmonic Master — XABCD scanner",
                   page_icon="📐", layout="wide")

st.title("Harmonic Master — XABCD scanner")
st.caption("Harmony 形态（XABCD）扫描器 · 数据源 Yahoo Finance · "
           "形态识别为技术分析工具，不构成投资建议。")

# ---------------- 侧边栏参数 ----------------
with st.sidebar:
    st.header("Parameters")
    symbol = st.text_input("Symbol (Yahoo Finance)", value="SPY").strip().upper()
    period = st.selectbox("Period", PERIODS, index=PERIODS.index("5y"))
    interval = st.selectbox("Interval", INTERVALS, index=INTERVALS.index("1d"))
    preset = st.selectbox("Pattern size preset", list(PRESETS),
                          index=list(PRESETS).index("Large (Macro)"))
    tol = st.slider("Ratio tolerance %", 1.0, 15.0, 6.0, 0.5)
    min_bars = st.slider("Min pattern bars", 5, 100, 15, 1)
    sl_mode = st.selectbox("Stop-loss mode", SL_MODES, index=0)

    with st.expander("Advanced", expanded=False):
        long_only = st.checkbox("Long only", value=False)
        req_s3 = st.checkbox("Require monthly S3 confluence", value=False)
        cypher = st.checkbox("Enable Cypher", value=False)

    run_clicked = st.button("Run scan", type="primary", width="stretch")
    st.divider()
    st.caption("Free 实例闲置后会休眠，首次访问需冷启动约 30–60 秒。")


def do_scan() -> None:
    """执行一次扫描并把结果写入 session_state。"""
    if not symbol:
        st.error("请输入股票代码，例如 SPY / AAPL / BTC-USD。")
        return
    try:
        with st.spinner(f"Fetching {symbol} ({period}, {interval}) and scanning…"):
            fig, pats, df = run_once(
                symbol=symbol, period=period, interval=interval, preset=preset,
                tol=tol, min_bars=int(min_bars), sl_mode=sl_mode,
                require_s3=req_s3, enable_cypher=cypher, long_only=long_only,
            )
        st.session_state["result"] = (fig, pats, df)
        st.session_state["error"] = None
        st.session_state["label"] = f"{symbol} · {period} · {interval} · {preset}"
    except Exception as exc:                                   # noqa: BLE001
        st.session_state["result"] = None
        st.session_state["error"] = f"{type(exc).__name__}: {exc}"


# 打开页面自动跑一次（默认参数）
if run_clicked or "result" not in st.session_state:
    do_scan()

error = st.session_state.get("error")
result = st.session_state.get("result")

if error:
    st.error(error)
    st.info("Yahoo Finance 在云主机共享 IP 下可能限流，稍等片刻点 Run scan 重试；"
            "也可换更短的 Period 或更长的 Interval。")

if result:
    fig, pats, df = result
    st.markdown(f"**{st.session_state.get('label', '')}** — "
                f"Bars: `{len(df)}` · Patterns found: `{len(pats)}`")
    st.plotly_chart(fig, width="stretch")

    if pats:
        rows = []
        for p in pats:
            rows.append({
                "Direction": "Bull" if p.bullish else "Bear",
                "Pattern": p.name,
                "Entry": round(p.entry, 4),
                "Stop": round(p.stop, 4),
                "TP1": round(p.tps[0], 4),
                "TP2": round(p.tps[1], 4),
                "TP3": round(p.tps[2], 4),
                "TP4": round(p.tps[3], 4),
                "S3": bool(p.s3_confluence),
                "D bar": int(p.di),
            })
        st.subheader("Patterns")
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.warning("当前参数下未识别到形态。可尝试调大 Ratio tolerance、"
                   "换 Pattern size preset，或放宽 Min pattern bars。")
