#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Harmonic Master — Streamlit 版入口。

Tab 1  Scanner      单标的实时扫描（Yahoo Finance，算法复用 app.py）
Tab 2  Chart grid   港股"近期谐波形态"清单的迷你图网格（离线快照）

本地运行：  streamlit run streamlit_app.py
Streamlit Cloud 入口文件：streamlit_app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import chart_grid as cg
from app import PRESETS, run_once

PERIODS = ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"]
INTERVALS = ["5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]
SL_MODES = ["legacy", "pointD", "tight", "atr"]

GRID_DATA = Path(__file__).with_name("grid_data.b64")

st.set_page_config(page_title="Harmonic Master — XABCD scanner",
                   page_icon="📐", layout="wide")

st.title("Harmonic Master — XABCD scanner")
st.caption("Harmony 形态（XABCD）扫描器 · 数据源 Yahoo Finance / 腾讯前复权 · "
           "形态识别为技术分析工具，不构成投资建议。")


@st.cache_data(show_spinner=False)
def _grid_items() -> list:
    return cg.load_payload(GRID_DATA.read_text().strip())


def render_grid_tab() -> None:
    """25 个近期形态的迷你图网格。"""
    try:
        items = _grid_items()
    except FileNotFoundError:
        st.error(f"缺少数据文件 {GRID_DATA.name}，Chart grid 不可用。")
        return

    st.markdown(
        "**港股谐波形态 · 近期形成清单** — 97 只恒指成分股 × 4 个预设尺寸全量扫描，"
        "取 **D 点距今 ≤ 30 根**（≈6 周）的形态，共 25 个 / 22 只标的。"
        "橙色折线为 X-A-B-C-D 五段，▲/▼ 为确认入场点，红虚线 = 止损，绿点线 = TP1。"
    )

    # ---------------- 筛选 ----------------
    c1, c2, c3, c4 = st.columns([1.3, 1.3, 1.3, 1])
    dirs = c1.multiselect("方向", ["Bull", "Bear"], default=["Bull", "Bear"])
    names = c2.multiselect("形态", sorted({i["nm"] for i in items}),
                           default=sorted({i["nm"] for i in items}))
    stats = c3.multiselect("状态", ["进行中", "已达TP1", "已止损"],
                           default=["进行中", "已达TP1", "已止损"])
    ncols = c4.slider("每行列数", 2, 6, 5, 1)

    sel = [
        it for it in items
        if ("Bull" if it["dr"] == "u" else "Bear") in dirs
        and it["nm"] in names
        and it["st"] in stats
    ]

    if not sel:
        st.warning("当前筛选条件下没有形态。放宽方向 / 形态 / 状态试试。")
        return

    n_bull = sum(1 for i in sel if i["dr"] == "u")
    st.markdown(
        f"显示 **{len(sel)}** 个形态 · 多 {n_bull} / 空 {len(sel) - n_bull} · "
        f"标的 {len({i['tk'] for i in sel})} 只"
    )

    st.plotly_chart(
        cg.build_grid(sel, ncols=ncols),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
        key=f"grid_{len(sel)}_{ncols}",
    )

    # ---------------- 放大单图 ----------------
    st.divider()
    st.subheader("放大查看")
    labels = [
        f"{it['tk']} · {'Bull' if it["dr"] == "u" else 'Bear'} {it['nm']} · "
        f"D {it['dd']} · {it['st']}"
        for it in sel
    ]
    pick = st.selectbox("选择形态", range(len(sel)), format_func=lambda i: labels[i])
    if pick is not None:
        it = sel[pick]
        r = it["rg"]
        st.plotly_chart(cg.build_single(sel, pick), width="stretch",
                        config={"displaylogo": False})
        m = st.columns(6)
        m[0].metric("入场", f"{it['e'][1]:,.2f}")
        m[1].metric("止损", f"{it['sl']:,.2f}")
        m[2].metric("TP1", f"{it['tp'][0]:,.2f}")
        m[3].metric("TP4", f"{it['tp'][3]:,.2f}")
        m[4].metric("入场后涨跌", f"{it['pn']:+.2f}%")
        m[5].metric("距 TP1 进度", f"{it['pg']:.0f}%")
        st.caption(
            f"比例：rAB {r['rAB']:.3f} · rBC {r['rBC']:.3f} · "
            f"rAD {r['rAD']:.3f} · rCD {r['rCD']:.3f} · rXC {r['rXC']:.3f}　|　"
            f"预设 {it['ps']} · 板块 {it['sc']} · D 点距今 {it['bd']} 根"
        )

    # ---------------- 明细表 ----------------
    with st.expander("明细表 / 导出 CSV", expanded=False):
        rows = [{
            "Ticker": it["tk"], "Sector": it["sc"],
            "Direction": "Bull" if it["dr"] == "u" else "Bear",
            "Pattern": it["nm"], "Preset": it["ps"], "Status": it["st"],
            "D date": it["dd"], "Bars since D": it["bd"],
            "Entry": it["e"][1], "Stop": it["sl"],
            "TP1": it["tp"][0], "TP2": it["tp"][1],
            "TP3": it["tp"][2], "TP4": it["tp"][3],
            "P&L since entry %": it["pn"], "Progress to TP1 %": it["pg"],
        } for it in sel]
        df_out = pd.DataFrame(rows)
        st.dataframe(df_out, width="stretch", hide_index=True)
        st.download_button(
            "下载 CSV", df_out.to_csv(index=False).encode("utf-8-sig"),
            file_name="hkex_harmonic_patterns_chartgrid.csv", mime="text/csv",
        )

    st.caption(
        "数据：腾讯前复权日线，最多 1200 根，截至 2026-12-09。"
        "扫描参数 tol 6.0 / min bars 15 / SL legacy / 不含 Cypher，"
        "四个预设 4·4、6·6、8·8、12·10 全跑。"
        "状态为样本内事后判定，不代表实时绩效；技术研究，非投资建议。"
    )


def render_scanner_tab() -> None:
    """原有单标的扫描。"""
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
        if not symbol:
            st.error("请输入股票代码，例如 SPY / AAPL / 2688.HK。")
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


tab_scan, tab_grid = st.tabs(["Scanner", "Chart grid"])
with tab_scan:
    render_scanner_tab()
with tab_grid:
    render_grid_tab()
