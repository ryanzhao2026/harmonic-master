#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Harmonic Master (Pine Script) 的 Python 可视化复刻版（修正版）。

修正点：
  1. Cypher 比例条件修正（rAB 区间 0.382~0.618 ± tol）
  2. 同时支持看涨 / 看空形态，并校验 pivot 高低交替方向
  3. zigzag 同一根 K 线同时是高低点时不再丢失低点
  4. 入场不早于 pivot 确认时间（D 点 + length 根），避免前视偏差
  5. 月度重采样兼容新旧 pandas（"ME" / "M"）
  6. yfinance 列名兼容；K 线改用 LineCollection/PatchCollection 提速
  7. 去除冗余判断；Cypher 仍默认关闭（--enable-cypher 开启）

依赖：pip install numpy pandas plotly yfinance gradio
  Colab/Jupyter：  launch_gradio()   # 网页界面（参数控件 + 图表）
  命令行：         python harmonics_plot.py --symbol SPY --period 5y --interval 1d
用法：
  python harmonics_plot.py --demo --show
  python harmonics_plot.py --symbol SPY --period 2y --show
  python harmonics_plot.py --csv my.csv --tol 6 --save out.png
"""
from __future__ import annotations
import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection, PatchCollection

C_BG, C_CARD, C_BORDER = "#F7F5EF", "#FFFDF8", "#E3DECF"
C_INK, C_BULL, C_BEAR, C_GOLD = "#1B1A16", "#1B6B4A", "#A8342A", "#B08A2E"

PATTERN_NAMES = ["Gartley", "Bat", "Butterfly", "Crab", "Deep Crab", "Cypher", "Shark"]

PRESETS = {
    "Small (Fast Scalp)": (4, 4),
    "Small-Medium (High Frequency)": (6, 6),
    "Medium (Standard)": (8, 8),
    "Large (Macro)": (12, 10),
    "X-Large (Deep Macro)": (15, 10),
}


@dataclass
class Config:
    preset: str = "Large (Macro)"
    tol_percent: float = 6.0
    min_c_retrance: float = 50.0
    min_pattern_bars: int = 15
    max_pattern_bars: int = 500
    max_confirm_bars: int = 10
    sl_mode: str = "legacy"       # legacy | pointD | tight | atr
    tp1: float = 1.5
    tp2: float = 2.0
    tp3: float = 3.0
    tp4: float = 4.0
    require_s3: bool = False
    enable_cypher: bool = False
    allow_bearish: bool = True

    @property
    def length(self) -> int:
        return PRESETS.get(self.preset, (12, 10))[0]

    @property
    def depth(self) -> int:
        return PRESETS.get(self.preset, (12, 10))[1]


@dataclass
class Pattern:
    idx: int
    name: str
    bullish: bool
    xi: int; x: float
    ai: int; a: float
    bi: int; b: float
    ci: int; c: float
    di: int; d: float
    entry_bar: int; entry: float
    stop: float
    tps: list
    ratios: dict
    s3_confluence: bool = False


# ---------- 1. Zigzag ----------
def zigzag(df: pd.DataFrame, length: int, depth: int):
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    raw = []
    for i in range(length, n - length):
        is_hi = high[i] == high[i - length:i + length + 1].max()
        is_lo = low[i] == low[i - length:i + length + 1].min()
        if is_hi:
            raw.append((i, float(high[i]), 1))
        if is_lo:                      # 不再用 elif，避免丢失低点
            raw.append((i, float(low[i]), -1))

    pivots = []
    for i, price, kind in raw:
        if not pivots:
            pivots.append((i, price, kind))
            continue
        li, lp, lk = pivots[-1]
        if kind == lk:
            if (kind > 0 and price > lp) or (kind < 0 and price < lp):
                pivots[-1] = (i, price, kind)
        elif i - li >= depth:
            pivots.append((i, price, kind))
    return pivots


# ---------- 2. 形态分类 ----------
def classify(x, a, b, c, d, tol_pct=6.0, min_c=50.0):
    xa, ab = abs(a - x), abs(b - a)
    bc, cd = abs(c - b), abs(d - c)
    ad, xc = abs(d - a), abs(c - x)

    rAB = ab / xa if xa else 0.0
    rBC = bc / ab if ab else 0.0
    rCD = cd / bc if bc else 0.0
    rAD = ad / xa if xa else 0.0
    rXC = xc / xa if xa else 0.0
    rCD_XC = cd / xc if xc else 0.0

    tol, min_ratio = tol_pct / 100.0, min_c / 100.0
    is_bullish = d < c
    c_exceeds_a = (c > a) if is_bullish else (c < a)
    d_exceeds_x = (d < x) if is_bullish else (d > x)
    near = lambda v, t: abs(v - t) <= t * tol

    idx = -1
    if not c_exceeds_a:
        if min_ratio <= rBC <= 0.886 * (1 + tol):
            if near(rAB, 0.618) and near(rAD, 0.786) and not d_exceeds_x:
                idx = 0
            elif 0.382 * (1 - tol) <= rAB <= 0.500 * (1 + tol) and near(rAD, 0.886) and not d_exceeds_x:
                idx = 1
            elif near(rAB, 0.786) and 1.272 * (1 - tol) <= rAD <= 1.618 * (1 + tol) and d_exceeds_x:
                idx = 2
            elif 0.382 * (1 - tol) <= rAB <= 0.618 * (1 + tol) and near(rAD, 1.618) and d_exceeds_x:
                idx = 3
            elif near(rAB, 0.886) and near(rAD, 1.618) and d_exceeds_x:
                idx = 4
    else:
        if 0.382 * (1 - tol) <= rAB <= 0.618 * (1 + tol) and \
           1.272 * (1 - tol) <= rXC <= 1.414 * (1 + tol) and near(rCD_XC, 0.786):
            idx = 5
        elif 1.13 * (1 - tol) <= rBC <= 1.618 * (1 + tol) and 0.886 * (1 - tol) <= rAD <= 1.130 * (1 + tol):
            idx = 6
    return idx, dict(rAB=rAB, rBC=rBC, rAD=rAD, rCD=rCD, rXC=rXC)


# ---------- 辅助 ----------
def calc_atr(df: pd.DataFrame, length=14):
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    atr = np.full(len(df), np.nan)
    if len(df) >= length:
        atr[length - 1] = tr[:length].mean()
        for i in range(length, len(df)):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return atr


def camarilla_s3(df: pd.DataFrame):
    try:
        monthly = df.resample("ME").agg({"high": "max", "low": "min", "close": "last"})
    except ValueError:                       # 旧版 pandas
        monthly = df.resample("M").agg({"high": "max", "low": "min", "close": "last"})
    monthly = monthly.shift(1)
    monthly["s3"] = monthly["close"] - (monthly["high"] - monthly["low"]) * 1.1 / 4.0
    return monthly["s3"].reindex(df.index, method="ffill")


# ---------- 3. 扫描 ----------
def scan_patterns(df: pd.DataFrame, pivots, cfg: Config):
    n = len(df)
    atr = calc_atr(df)
    s3 = camarilla_s3(df) if isinstance(df.index, pd.DatetimeIndex) else pd.Series(np.nan, index=df.index)
    close = df["close"].to_numpy()
    found = []

    for j in range(len(pivots) - 4):
        (xi, x, xk), (ai, a, _), (bi, b, _), (ci, c, _), (di, d, dk) = pivots[j:j + 5]

        bullish = d < c
        if bullish and not (xk < 0 and dk < 0):        # 看涨：X、D 须为低点
            continue
        if (not bullish) and not (xk > 0 and dk > 0):  # 看空：X、D 须为高点
            continue
        if not bullish and not cfg.allow_bearish:
            continue

        width = di - xi
        if not (cfg.min_pattern_bars <= width <= cfg.max_pattern_bars):
            continue

        idx, ratios = classify(x, a, b, c, d, cfg.tol_percent, cfg.min_c_retrance)
        if idx < 0:
            continue
        if PATTERN_NAMES[idx] == "Cypher" and not cfg.enable_cypher:
            continue

        # 入场：pivot 在 di+length 才能被确认，入场不得早于此
        start = max(di + 1, di + cfg.length)
        entry_bar, entry = None, None
        for pos in range(start, min(start + cfg.max_confirm_bars, n)):
            if (bullish and close[pos] > d) or ((not bullish) and close[pos] < d):
                entry_bar, entry = pos, float(close[pos])
                break
        if entry_bar is None:
            continue

        sgn = 1 if bullish else -1
        if cfg.sl_mode == "tight":
            stop = d * (1 - 0.002 * sgn)
        elif cfg.sl_mode == "pointD":
            stop = d * (1 - 0.010 * sgn)
        elif cfg.sl_mode == "atr":
            stop = d - sgn * atr[di]
        else:
            stop = (min(d, x) * 0.99) if bullish else (max(d, x) * 1.01)

        risk = (entry - stop) * sgn
        if not np.isfinite(risk) or risk <= 0:
            continue

        s3_val = s3.iloc[di]
        conf = bool(not np.isnan(s3_val) and abs(d - s3_val) / s3_val <= 0.005)
        if cfg.require_s3 and not conf:
            continue

        found.append(Pattern(
            idx=idx, name=PATTERN_NAMES[idx], bullish=bullish,
            xi=xi, x=x, ai=ai, a=a, bi=bi, b=b, ci=ci, c=c, di=di, d=d,
            entry_bar=entry_bar, entry=entry, stop=float(stop),
            tps=[entry + sgn * risk * m for m in (cfg.tp1, cfg.tp2, cfg.tp3, cfg.tp4)],
            ratios=ratios, s3_confluence=conf,
        ))

    seen, unique = set(), []
    for p in found:
        if p.di not in seen:
            seen.add(p.di)
            unique.append(p)
    return unique


# ---------- 4. 绘图 ----------
def plot_all(df, patterns, cfg, outfile="harmonics_plot.png", show=False):
    n = len(df)
    fig, ax = plt.subplots(figsize=(18, 10))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    up = c >= o
    cols = np.where(up, C_BULL, C_BEAR)
    ax.add_collection(LineCollection(
        [[(i, l[i]), (i, h[i])] for i in range(n)], colors=cols, linewidths=0.7, zorder=2))
    min_h = float(np.nanstd(c)) * 0.002
    rects = [Rectangle((i - 0.35, min(o[i], c[i])), 0.7, max(abs(c[i] - o[i]), min_h)) for i in range(n)]
    ax.add_collection(PatchCollection(rects, facecolors=cols, edgecolors=cols, zorder=3))
    ax.set_ylim(np.nanmin(l) * 0.97, np.nanmax(h) * 1.03)

    for p in patterns:
        col_dir = C_BULL if p.bullish else C_BEAR
        px = [p.xi, p.ai, p.bi, p.ci, p.di]
        py = [p.x, p.a, p.b, p.c, p.d]
        for u, v, w in ((0, 1, 2), (2, 3, 4)):
            ax.fill([px[u], px[v], px[w]], [py[u], py[v], py[w]], color=C_GOLD, alpha=0.18, zorder=4)
            ax.plot([px[u], px[v], px[w]], [py[u], py[v], py[w]], color=C_GOLD, lw=1.8, zorder=5)

        tag = (f"{'Bull' if p.bullish else 'Bear'} {p.name} "
               f"[B:{p.ratios['rAB']:.2f} C:{p.ratios['rBC']:.2f} D:{p.ratios['rAD']:.2f}]"
               + ("  S3✓" if p.s3_confluence else ""))
        ax.annotate(tag, (p.di, p.d), xytext=(0, -26 if p.bullish else 26), textcoords="offset points",
                    ha="center", fontsize=8.5, color=C_GOLD,
                    bbox=dict(boxstyle="round,pad=0.25", fc=C_CARD, ec=C_BORDER), zorder=8)

        ax.plot(p.entry_bar, p.entry, marker="^" if p.bullish else "v", color=col_dir, ms=10, zorder=9)
        ext = 35
        ax.hlines(p.stop, p.entry_bar, p.entry_bar + ext, colors=C_BEAR, lw=2, zorder=6)
        ax.hlines(p.entry, p.entry_bar, p.entry_bar + ext, colors=C_INK, lw=1.2, linestyles="dashed", zorder=6)
        for k, tp in enumerate(p.tps):
            ax.hlines(tp, p.entry_bar, p.entry_bar + ext, colors=C_BULL, lw=2, alpha=1.0 - 0.18 * k, zorder=6)
            ax.text(p.entry_bar + ext + 1, tp, f"TP{k+1} {tp:.2f}", color=C_BULL, fontsize=8, va="center")
        ax.text(p.entry_bar + ext + 1, p.entry, "ENTRY", color=C_INK, fontsize=8, va="center")
        ax.text(p.entry_bar + ext + 1, p.stop, f"SL {p.stop:.2f}", color=C_BEAR, fontsize=8, va="center")

    ax.set_xlim(-5, n + 55)
    ax.set_title(f"Harmonic Master — {cfg.preset}  ({len(patterns)} patterns)", color=C_INK, pad=14)
    ax.grid(alpha=0.15, color=C_BORDER)
    for s in ax.spines.values():
        s.set_color(C_BORDER)
    ax.tick_params(colors=C_INK)

    if isinstance(df.index, pd.DatetimeIndex):
        step = max(1, n // 8)
        idxs = list(range(0, n, step))
        ax.set_xticks(idxs)
        ax.set_xticklabels([df.index[i].strftime("%Y-%m-%d") for i in idxs], rotation=25)

    ax.legend(handles=[
        Line2D([0], [0], color=C_GOLD, lw=2, label="Harmonic XABCD"),
        Line2D([0], [0], color=C_BULL, lw=2, label="TP / Buy"),
        Line2D([0], [0], color=C_BEAR, lw=2, label="Stop Loss"),
    ], loc="upper left", facecolor=C_CARD, edgecolor=C_BORDER, labelcolor=C_INK)

    fig.tight_layout()
    fig.savefig(outfile, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved chart -> {outfile}")
    if show:
        plt.show()



# ---------- 4b. Plotly 交互图 ----------
def plot_plotly(df, patterns, cfg, title_extra=""):
    """返回 plotly Figure（不导出文件）。"""
    import plotly.graph_objects as go
    x_axis = df.index
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x_axis, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        increasing_line_color=C_BULL, decreasing_line_color=C_BEAR,
        increasing_fillcolor=C_BULL, decreasing_fillcolor=C_BEAR, name="Price"))

    def xv(i):
        return x_axis[min(max(int(i), 0), len(x_axis) - 1)]

    def x_ext(i, ext=35):
        j = min(int(i) + ext, len(x_axis) - 1)
        return x_axis[j]

    for p in patterns:
        pts = [(p.xi, p.x, "X"), (p.ai, p.a, "A"), (p.bi, p.b, "B"), (p.ci, p.c, "C"), (p.di, p.d, "D")]
        side = "Bull" if p.bullish else "Bear"
        fig.add_trace(go.Scatter(
            x=[xv(i) for i, _, _ in pts], y=[v for _, v, _ in pts],
            mode="lines+markers+text", text=[t for _, _, t in pts], textposition="top center",
            line=dict(color=C_GOLD, width=2), marker=dict(size=7, color=C_GOLD),
            name=f"{side} {p.name}", legendgroup=f"{p.di}",
            hovertemplate="%{text}: %{y:.2f}<extra>" + f"{side} {p.name}" + "</extra>"))
        # 两个三角形填充：XAB 与 BCD
        for u, v, w in ((0, 1, 2), (2, 3, 4)):
            tri = [pts[u], pts[v], pts[w], pts[u]]
            fig.add_trace(go.Scatter(
                x=[xv(i) for i, _, _ in tri], y=[val for _, val, _ in tri],
                fill="toself", mode="none", fillcolor="rgba(176,138,46,0.18)",
                showlegend=False, hoverinfo="skip", legendgroup=f"{p.di}"))
        fig.add_annotation(
            x=xv(p.di), y=p.d, ay=40 if p.bullish else -40, ax=0, showarrow=True, arrowcolor=C_GOLD,
            text=f"{side} {p.name}<br>B:{p.ratios['rAB']:.2f} C:{p.ratios['rBC']:.2f} D:{p.ratios['rAD']:.2f}"
                 + ("<br>S3✓" if p.s3_confluence else ""),
            font=dict(size=11, color=C_GOLD), bgcolor=C_CARD, bordercolor=C_BORDER)
        fig.add_trace(go.Scatter(
            x=[xv(p.entry_bar)], y=[p.entry], mode="markers",
            marker=dict(symbol="triangle-up" if p.bullish else "triangle-down", size=14,
                        color=C_BULL if p.bullish else C_BEAR),
            name="Entry", showlegend=False, legendgroup=f"{p.di}",
            hovertemplate=f"Entry {p.entry:.2f}<extra></extra>"))
        x0, x1 = xv(p.entry_bar), x_ext(p.entry_bar)
        fig.add_shape(type="line", x0=x0, x1=x1, y0=p.stop, y1=p.stop, line=dict(color=C_BEAR, width=2))
        fig.add_shape(type="line", x0=x0, x1=x1, y0=p.entry, y1=p.entry, line=dict(color=C_INK, width=1.2, dash="dash"))
        fig.add_annotation(x=x1, y=p.stop, text=f"SL {p.stop:.2f}", showarrow=False, xanchor="left",
                           font=dict(color=C_BEAR, size=10))
        fig.add_annotation(x=x1, y=p.entry, text="ENTRY", showarrow=False, xanchor="left",
                           font=dict(color=C_INK, size=10))
        for k, tp in enumerate(p.tps):
            fig.add_shape(type="line", x0=x0, x1=x1, y0=tp, y1=tp,
                          line=dict(color=C_BULL, width=2), opacity=1.0 - 0.18 * k)
            fig.add_annotation(x=x1, y=tp, text=f"TP{k+1} {tp:.2f}", showarrow=False, xanchor="left",
                               font=dict(color=C_BULL, size=10))

    fig.update_layout(
        title=f"Harmonic Master {title_extra}— {cfg.preset} ({len(patterns)} patterns)",
        paper_bgcolor=C_BG, plot_bgcolor=C_BG, font=dict(color=C_INK),
        xaxis=dict(rangeslider=dict(visible=False), gridcolor=C_BORDER),
        yaxis=dict(gridcolor=C_BORDER, side="right"),
        height=800, hovermode="x unified", margin=dict(r=120))
    return fig


# ---------- 5. 数据 ----------
def demo_data(n=700):
    rng = np.random.default_rng(7)
    t = np.arange(n)
    close = 100 + 0.08 * t + 7 * np.sin(t / 22) + 2.5 * np.sin(t / 7) + rng.normal(0, 0.5, n)
    op = np.concatenate([[close[0]], close[:-1]]) + rng.normal(0, 0.15, n)
    hi = np.maximum(op, close) + np.abs(rng.normal(0, 0.5, n))
    lo = np.minimum(op, close) - np.abs(rng.normal(0, 0.5, n))
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close}, index=idx)


def load_data(args):
    if args.demo:
        return demo_data()
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["date"]).set_index("date")
        return df[["open", "high", "low", "close"]].sort_index()
    import yfinance as yf
    df = yf.download(args.symbol, period=args.period, interval=args.interval,
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[["open", "high", "low", "close"]].dropna()
    if df.empty:
        raise ValueError(f"No price data returned for {args.symbol} ({args.period}, {args.interval}). "
                         "Yahoo Finance may have rate-limited this request — please retry shortly.")
    return df


def run_once(symbol="SPY", period="5y", interval="1d", preset="Large (Macro)", tol=6.0,
             min_bars=15, sl_mode="legacy", require_s3=False, enable_cypher=False,
             long_only=False, csv=None):
    """一次完整流程：取数 → zigzag → 识别 → 返回 (fig, patterns, df)。"""
    class A: pass
    a = A(); a.demo = False; a.csv = csv; a.symbol = symbol; a.period = period; a.interval = interval
    df = load_data(a)
    cfg = Config(preset=preset, tol_percent=tol, min_pattern_bars=min_bars, sl_mode=sl_mode,
                 require_s3=require_s3, enable_cypher=enable_cypher, allow_bearish=not long_only)
    patterns = scan_patterns(df, zigzag(df, cfg.length, cfg.depth), cfg)
    fig = plot_plotly(df, patterns, cfg, title_extra=f"{symbol} {interval} ")
    return fig, patterns, df


def app():
    """Jupyter / Colab 交互界面：改参数后点 Run，图表直接显示在下方。"""
    import ipywidgets as w
    from IPython.display import display, clear_output

    symbol = w.Text(value="SPY", description="Symbol")
    period = w.Dropdown(options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"], value="5y", description="Period")
    interval = w.Dropdown(options=["5m", "15m", "30m", "1h", "1d", "1wk", "1mo"], value="1d", description="Interval")
    preset = w.Dropdown(options=list(PRESETS), value="Large (Macro)", description="Preset")
    tol = w.FloatSlider(value=6.0, min=1, max=15, step=0.5, description="Tol %")
    min_bars = w.IntSlider(value=15, min=5, max=100, description="Min bars")
    sl_mode = w.Dropdown(options=["legacy", "pointD", "tight", "atr"], value="legacy", description="SL mode")
    long_only = w.Checkbox(value=False, description="Long only")
    req_s3 = w.Checkbox(value=False, description="Require S3")
    cypher = w.Checkbox(value=False, description="Enable Cypher")
    btn = w.Button(description="Run", button_style="primary", icon="play")
    out = w.Output()

    def on_run(_):
        with out:
            clear_output(wait=True)
            try:
                fig, pats, df = run_once(symbol.value.strip(), period.value, interval.value, preset.value,
                                         tol.value, min_bars.value, sl_mode.value, req_s3.value,
                                         cypher.value, long_only.value)
                print(f"Bars: {len(df)} | patterns found: {len(pats)}")
                for p in pats:
                    print(f"  {'Bull' if p.bullish else 'Bear'} {p.name:<10} entry={p.entry:.2f} "
                          f"SL={p.stop:.2f} TP1={p.tps[0]:.2f} TP2={p.tps[1]:.2f} S3={p.s3_confluence}")
                fig.show()
            except Exception as e:
                print("Error:", e)

    btn.on_click(on_run)
    ui = w.VBox([w.HBox([symbol, period, interval]), w.HBox([preset, tol, min_bars]),
                 w.HBox([sl_mode, long_only, req_s3, cypher]), btn, out])
    display(ui)
    on_run(None)          # 打开即跑一次


def launch_gradio(share=True):
    """Gradio 网页界面：左侧参数控件，右侧 plotly 图表。Colab 里会给出可点击链接。"""
    import gradio as gr

    def run(symbol, period, interval, preset, tol, min_bars, sl_mode, long_only, req_s3, cypher):
        try:
            fig, pats, df = run_once(symbol.strip(), period, interval, preset, tol, int(min_bars),
                                     sl_mode, req_s3, cypher, long_only)
        except Exception as e:
            raise gr.Error(f"{e}")
        lines = [f"Bars: {len(df)} | patterns found: {len(pats)}"]
        for p in pats:
            lines.append(f"{'Bull' if p.bullish else 'Bear'} {p.name:<10} entry={p.entry:.2f} "
                         f"SL={p.stop:.2f} TP1={p.tps[0]:.2f} TP2={p.tps[1]:.2f} "
                         f"TP3={p.tps[2]:.2f} TP4={p.tps[3]:.2f} S3={p.s3_confluence}")
        return fig, "\n".join(lines)

    with gr.Blocks(title="Harmonic Master") as demo:
        gr.Markdown("## Harmonic Master — XABCD scanner")
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                symbol = gr.Textbox(value="SPY", label="Symbol (Yahoo Finance)")
                period = gr.Dropdown(["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"], value="5y", label="Period")
                interval = gr.Dropdown(["5m", "15m", "30m", "1h", "1d", "1wk", "1mo"], value="1d", label="Interval")
                preset = gr.Dropdown(list(PRESETS), value="Large (Macro)", label="Pattern size preset")
                tol = gr.Slider(1, 15, value=6, step=0.5, label="Ratio tolerance %")
                min_bars = gr.Slider(5, 100, value=15, step=1, label="Min pattern bars")
                sl_mode = gr.Dropdown(["legacy", "pointD", "tight", "atr"], value="legacy", label="Stop-loss mode")
                long_only = gr.Checkbox(False, label="Long only")
                req_s3 = gr.Checkbox(False, label="Require monthly S3 confluence")
                cypher = gr.Checkbox(False, label="Enable Cypher")
                btn = gr.Button("Run", variant="primary")
            with gr.Column(scale=4):
                plot = gr.Plot(label="Chart")
                info = gr.Textbox(label="Patterns", lines=6)
        inputs = [symbol, period, interval, preset, tol, min_bars, sl_mode, long_only, req_s3, cypher]
        btn.click(run, inputs, [plot, info])
        demo.load(run, inputs, [plot, info])      # 打开页面时自动跑一次
    if share is not None:
        demo.launch(share=share, server_name="0.0.0.0",
                    server_port=int(os.environ.get("PORT", "7860")))
    return demo


def main(argv=None):
    """命令行：直接弹出 plotly 图表（不导出文件）。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--period", default="5y")
    ap.add_argument("--interval", default="1d")
    ap.add_argument("--preset", default="Large (Macro)", choices=list(PRESETS))
    ap.add_argument("--tol", type=float, default=6.0)
    ap.add_argument("--min-bars", type=int, default=15)
    ap.add_argument("--sl-mode", default="legacy", choices=["legacy", "pointD", "tight", "atr"])
    ap.add_argument("--require-s3", action="store_true")
    ap.add_argument("--enable-cypher", action="store_true")
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--gradio", action="store_true", help="启动 Gradio 网页界面")
    args, _ = ap.parse_known_args(argv)
    if args.gradio:
        return launch_gradio()   # 忽略 Jupyter/Colab 注入的 -f 参数
    fig, pats, df = run_once(args.symbol, args.period, args.interval, args.preset, args.tol,
                             args.min_bars, args.sl_mode, args.require_s3, args.enable_cypher,
                             args.long_only, args.csv)
    print(f"Bars: {len(df)} | patterns found: {len(pats)}")
    fig.show()
    return fig


# ---------- 入口（Render / 本地） ----------
if __name__ == "__main__":
    launch_gradio(share=False)
