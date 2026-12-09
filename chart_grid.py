#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chart-grid renderer for the harmonic pattern shortlist.

Builds one Plotly figure containing a grid of small XABCD charts
(candlesticks + X-A-B-C-D legs + entry/SL/TP levels) so the whole
shortlist can be eyeballed on a single screen.
"""
from __future__ import annotations

import base64
import json
import zlib

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# palette mirrors app.py
C_BG, C_CARD, C_BORDER = "#F7F5EF", "#FFFDF8", "#E3DECF"
C_INK, C_BULL, C_BEAR, C_GOLD = "#1B1A16", "#1B6B4A", "#A8342A", "#B08A2E"
C_TP, C_SL, C_ENTRY = "#2E7D5B", "#B23A2E", "#4A4A4A"

STATUS_COLOR = {"进行中": C_GOLD, "已达TP1": C_TP, "已止损": C_SL}


def load_payload(b64: str) -> list:
    """Decode the embedded, zlib-compressed shortlist payload."""
    return json.loads(zlib.decompress(base64.b64decode(b64)).decode("utf-8"))


def _cell_traces(item: dict):
    """Return (candlestick, xabcd line, marker, hlines-ish shapes) for one pattern."""
    hi = [v / 100.0 for v in item["h"]]
    lo = [v / 100.0 for v in item["l"]]
    cl = [v / 100.0 for v in item["c"]]
    op = [cl[0]] + cl[:-1]                      # reconstruct open from prev close
    x = list(range(len(cl)))

    swing_up = item["dr"] == "u"
    up = "Bull" if swing_up else "Bear"
    leg_color = C_BULL if swing_up else C_BEAR

    cand = go.Candlestick(
        x=x, open=op, high=hi, low=lo, close=cl,
        increasing_line_color=C_BULL, increasing_fillcolor=C_BULL,
        decreasing_line_color=C_BEAR, decreasing_fillcolor=C_BEAR,
        line_width=0.7, showlegend=False, whiskerwidth=0.2,
    )

    order = ["X", "A", "B", "C", "D"]
    px = [item["p"][k][0] for k in order]
    py = [item["p"][k][1] for k in order]
    leg = go.Scatter(
        x=px, y=py, mode="lines",
        line=dict(color=C_GOLD, width=1.6),
        hoverinfo="skip", showlegend=False,
    )
    pts = go.Scatter(
        x=px, y=py, mode="markers+text",
        marker=dict(size=4.5, color=C_GOLD, line=dict(color=C_CARD, width=0.8)),
        text=order, textposition="top center",
        textfont=dict(size=8, color=C_INK),
        hovertext=[f"{k} {v:,.3f}" for k, v in zip(order, py)],
        hoverinfo="text", showlegend=False,
    )

    # entry marker (triangle) right at the confirmation bar
    ex, ey = item["e"]
    ent = go.Scatter(
        x=[ex], y=[ey], mode="markers",
        marker=dict(symbol="triangle-up" if swing_up else "triangle-down",
                    size=6, color=C_ENTRY),
        hovertext=[f"entry {ey:,.3f}"], hoverinfo="text", showlegend=False,
    )
    return cand, leg, pts, ent


def _fmt_d(d: str) -> str:
    """'26-11-30' -> 'Nov 30' (falls back to the raw string)."""
    try:
        yy, mm, dd = d.split("-")
        m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][int(mm) - 1]
        return f"{m} {int(dd)}"
    except Exception:                                          # noqa: BLE001
        return d


def build_grid(items: list, ncols: int = 5, cell_h: int = 190, cell_w: int = 300) -> go.Figure:
    n = len(items)
    ncols = max(1, min(ncols, n))
    nrows = (n + ncols - 1) // ncols

    titles = []
    for it in items:
        arrow = "\u25b2" if it["dr"] == "u" else "\u25bc"
        titles.append(
            f"<b>{it['tk']}</b> {arrow} {it['nm']}<br>"
            f"<span style='font-size:9px;color:#6b6659'>D {it['dd'][5:]} · "
            f"{it['bd']} bars · {it['st']}</span>"
        )

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=titles,
        horizontal_spacing=0.035, vertical_spacing=0.055,
    )

    for i, it in enumerate(items):
        r, c = divmod(i, ncols)
        r, c = r + 1, c + 1
        cand, leg, pts, ent = _cell_traces(it)
        fig.add_trace(cand, row=r, col=c)
        fig.add_trace(leg, row=r, col=c)
        fig.add_trace(pts, row=r, col=c)
        fig.add_trace(ent, row=r, col=c)

        # price levels: stop / entry / TP1..TP4
        lo_px = min(it["l"]) / 100.0
        hi_px = max(it["h"]) / 100.0
        span = max(hi_px - lo_px, 1e-9)
        # grid cells only draw SL + TP1, so keep the band tight around those
        y_lo = min(lo_px, it["sl"], it["tp"][0]) - span * 0.08
        y_hi = max(hi_px, it["sl"], it["tp"][0]) + span * 0.08

        fig.add_hline(y=it["sl"], row=r, col=c,
                      line=dict(color=C_SL, width=1, dash="dash"))
        fig.add_hline(y=it["tp"][0], row=r, col=c,
                      line=dict(color=C_TP, width=1, dash="dot"))
        fig.update_yaxes(row=r, col=c, range=[y_lo, y_hi], showgrid=True,
                         gridcolor="rgba(0,0,0,0.05)", zeroline=False,
                         tickfont=dict(size=7, color="#6b6659"), nticks=4)

    fig.update_xaxes(rangeslider_visible=False, showgrid=False,
                     tickfont=dict(size=7, color="#6b6659"), nticks=4)
    # x tick labels only on the bottom-most cell of each column, showing dates
    for i in range(n):
        r, c = divmod(i, ncols)
        if r < nrows - 1:
            fig.update_xaxes(row=r + 1, col=c + 1, showticklabels=False)
        else:
            dt = items[i].get("dt") or []
            nb = len(dt)
            if nb >= 4:
                k = max(1, nb // 3)
                pos = [0, k, 2 * k, nb - 1]
                fig.update_xaxes(row=r + 1, col=c + 1, tickmode="array",
                                 tickvals=pos,
                                 ticktext=[_fmt_d(dt[p]) for p in pos])
    fig.update_layout(
        height=cell_h * nrows + 46,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=C_BG, plot_bgcolor=C_CARD,
        font=dict(family="Inter, system-ui, sans-serif", color=C_INK),
        showlegend=False, dragmode="pan",
    )
    for ann in fig.layout.annotations:
        ann.font.update(size=10, color=C_INK)
        ann.update(xanchor="left", x=ann.x - 0.052, align="left")
    return fig


def build_single(items: list, idx: int) -> go.Figure:
    """Large single-pattern chart (used for the drill-down view)."""
    fig = go.Figure()
    it = items[idx]
    cand, leg, pts, ent = _cell_traces(it)
    for tr in (cand, leg, pts, ent):
        fig.add_trace(tr)
    for v, col, dash, name in (
        (it["sl"], C_SL, "dash", f"SL {it['sl']:,.2f}"),
        (it["tp"][0], C_TP, "dot", f"TP1 {it['tp'][0]:,.2f}"),
        (it["tp"][1], C_TP, "dot", f"TP2 {it['tp'][1]:,.2f}"),
        (it["tp"][2], C_TP, "dot", f"TP3 {it['tp'][2]:,.2f}"),
        (it["tp"][3], C_TP, "dot", f"TP4 {it['tp'][3]:,.2f}"),
    ):
        fig.add_hline(y=v, line=dict(color=col, width=1, dash=dash),
                      annotation_text=name, annotation_position="right",
                      annotation_font=dict(size=9, color=col))
    fig.update_xaxes(rangeslider_visible=False, showgrid=False)
    fig.update_layout(
        title=f"{it['tk']} — {'Bull' if it['dr'] == 'u' else 'Bear'} {it['nm']} · "
              f"{it['ps']} · D {it['dd']}",
        height=560, paper_bgcolor=C_BG, plot_bgcolor=C_CARD,
        margin=dict(l=8, r=90, t=48, b=8), showlegend=False,
        font=dict(color=C_INK),
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)", zeroline=False)
    return fig
