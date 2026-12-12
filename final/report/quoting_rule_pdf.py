"""Builds QuotingRule_Parameters.pdf: the quoting rule, its parameters, and what each one does.

Numbers and charts are computed here from src/quoting.py, the locked settings and TRAINING games
only, except the extended-sweep note on page 5 (typed in) and the made-up curves on pages 6-7. Held-out games and the 2026-27 season are never read.

Run:  uv run python final/report/quoting_rule_pdf.py    (needs Chrome to print the PDF)
"""

import base64
import io
import math
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import backtest as bt
import backtest_batch as bb
import batch_compare as bc
import lead_lag as ll
import quoting as qt
from stern import basket_sensitivity
from tune import load_locked

OUT = ROOT / "QuotingRule_Parameters.pdf"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
NOW = load_locked()                       # w=0.4 B=0.6 J=2 T=15
WIDE = replace(NOW, b=1.0, jump=5.0)      # the wider candidate (training games only, not locked)
GAME = "0022500427"                       # PHI @ CHI, Dec 26 2025: a close training game
BLUE, ORANGE, AQUA, INK, MUTE = "#257de0", "#f47230", "#00b894", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTE,
    "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK, "axes.grid": True,
    "grid.color": "#ececec", "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "svg.fonttype": "path"})


def svg(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(buf.getvalue()).decode()}">'


# ------------------------------------------------------------------ charts

def fig_center() -> str:
    """Where the center lands between Kalshi (62) and the model (66) for each w."""
    fig, ax = plt.subplots(figsize=(6.6, 1.25))
    ax.plot([62, 66], [0, 0], color="#cccccc", lw=3, zorder=1)
    ax.plot(62, 0, "o", ms=12, color=BLUE)
    ax.plot(66, 0, "o", ms=12, color=MUTE)
    ax.text(62, -.5, "Kalshi's price\n62¢  (w = 0)", ha="center", va="top")
    ax.text(66, -.5, "our model\n66¢  (w = 1)", ha="center", va="top")
    c = NOW.w * 66 + (1 - NOW.w) * 62
    ax.plot(c, 0, "D", ms=11, color=ORANGE)
    ax.text(c, .42, f"our center: {c:.1f}¢  (w = {NOW.w:g})", ha="center", weight="bold")
    ax.set(xlim=(61, 67), ylim=(-1.7, 1.1))
    ax.axis("off")
    return svg(fig)


def fig_width() -> str:
    """Half-spread through a tied game for three B."""
    mins = np.linspace(48, .5, 400)
    sens = 100 * basket_sensitivity(.5, mins * 60, NOW.sigma)
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    for b, color, label in ((.3, "#999999", "B = 0.3 (first guess)"), (NOW.b, ORANGE, f"B = {NOW.b:g} (current)"),
                            (WIDE.b, AQUA, f"B = {WIDE.b:.1f} (wider candidate)")):
        h = np.maximum(NOW.h_min, NOW.a + b * sens)
        ax.plot(48 - mins, h, color=color, label=label)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", frameon=False)  # same order as the lines
    ax.set(xlabel="minutes played (price at 50¢ the whole way)", ylabel="half-spread h (¢)",
           xlim=(0, 48), ylim=(0, 22), xticks=range(0, 49, 12))
    return svg(fig)


def fig_skew() -> str:
    q = np.array([-100, 100])
    h = 4.0
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    c = 60 - q / 100 * h
    ax.axhline(60, color=BLUE)
    ax.plot(q, c + h, color=ORANGE)
    ax.plot(q, c - h, color=ORANGE, ls="--")
    ax.text(-30, 60.5, "center before the lean")
    ax.text(-40, 66.4, "our ask", weight="bold")
    ax.text(-40, 54.9, "our bid", weight="bold")
    ax.set(xlabel="contracts we hold (+ = we own the home team winning)", ylabel="price (¢)", xlim=(-103, 103), ylim=(50, 70))
    return svg(fig)


def load_game():
    game = pd.read_parquet(bc.GAMES_PATH).set_index("game_id").loc[GAME]
    assert game["date"] <= bc.WINDOW[1]   # a training game
    plays, trades = ll.load_game(GAME, game["ticker"], allowed=False, folder=bb.TRAIN_DIR)
    return game, plays, trades


def fig_guard(plays, trades) -> tuple[str, dict]:
    """Four real minutes with a 2-5¢ jump and a 5¢+ jump: when each guard stops quoting."""
    f = bt.game_seconds(plays, trades, 12.9, NOW)
    p = f["p_market"].to_numpy()
    q4 = np.flatnonzero(f["period"] == 4)
    paused = {j: qt.seconds_since_jump(p, replace(NOW, jump=j)) < NOW.cooldown for j in (2., 5.)}
    n = 240
    # the window where the two guards differ most while both trip and neither is always on
    best = max((s for s in range(q4[0], q4[-1] - n, 10) if p[s:s+n].min() > 10 and p[s:s+n].max() < 90
                and paused[5.][s:s+n].mean() > .06 and paused[2.][s:s+n].mean() < .7),
               key=lambda s: paused[2.][s:s+n].mean() - paused[5.][s:s+n].mean())
    t, w = np.arange(n), slice(best, best + n)
    fig, (ax, bar) = plt.subplots(2, 1, figsize=(6.6, 2.9), sharex=True, height_ratios=[3, 1.1])
    ax.plot(t, p[w], color=BLUE, drawstyle="steps-post")
    ax.set(ylabel="Kalshi's price (¢)")
    for y, j, color, name in ((1, 2., ORANGE, "J = 2¢ (current)"), (0, 5., AQUA, "J = 5¢ (candidate)")):
        on = paused[j][w]
        edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        bar.broken_barh([(a, b - a) for a, b in zip(edge[::2], edge[1::2])], (y - .32, .64), color=color)
    bar.set(yticks=[0, 1], yticklabels=["J = 5¢ (candidate)", "J = 2¢ (current)"], ylim=(-.6, 1.6), xlim=(0, n),
            xlabel="seconds   ·   colored = quotes pulled")
    bar.grid(axis="y", visible=False)
    q = {j: 100 * paused[j][w].mean() for j in paused}
    return svg(fig), q


def fig_game(game, plays, trades) -> tuple[str, dict]:
    """The same 4th quarter under both settings, with the simulated conservative fills."""
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.5), sharex=True, sharey=True)
    info = {}
    for ax, params, color, name in ((axes[0], NOW, ORANGE, "Current: B = 0.6, J = 2¢"),
                                    (axes[1], WIDE, AQUA, "Wider candidate: B = 1.0, J = 5¢")):
        f = bt.game_seconds(plays, trades, 12.9, params)
        fills = bt.simulate(f, trades, params)
        path = bt.quote_path(f, fills, params)
        q4 = np.flatnonzero(f["period"] == 4)
        x = (np.arange(len(f)) - q4[0]) / 60
        ax.fill_between(x, path["bid"], path["ask"], color=color, alpha=.35, lw=0, step="post")
        ax.plot(x, f["p_market"], color=BLUE, lw=1.3)
        mine = fills[fills["second"] >= q4[0]]
        for side, m in ((1, "^"), (-1, "v")):
            s = mine[mine["side"] == side]
            ax.plot(x[s["second"]], s["price"], m, ms=8, color=INK, mec="white", mew=1, ls="none")
        ax.set_title(f"{name}   ·   {len(mine)} fills this quarter", loc="left", fontsize=9.5, weight="bold")
        ax.set(ylabel="price (¢)", ylim=(0, 105), xlim=(0, x[q4[-1]]))
        info[name] = len(mine)
    axes[1].set_xlabel("real minutes since the 4th quarter began")
    return svg(fig), info


def sweep() -> pd.DataFrame:
    """Saved tuning runs (training games, conservative fills, 12.9 s): w = 0.4, T = 15 s."""
    t = pd.read_parquet(bc.PROCESSED / "tune_train.parquet")
    t = t[(t["rule"] == "strict") & (t["w"] == NOW.w) & (t["cooldown"] == NOW.cooldown) & t["stale_jump"].isna()]
    g = t.groupby(["b", "jump"])
    out = g[["pnl_dollars", "fills"]].mean()
    out["ci"] = 1.96 * g["pnl_dollars"].std() / np.sqrt(g.size())
    assert (g.size() == 792).all()
    return out


def fig_sweep(s: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    bs = [.4, .5, .6, .8, 1.0, 1.5]
    for j, color, dx, name in ((2., ORANGE, -.006, "J = 2¢"), (5., AQUA, .006, "J = 5¢")):
        d = s.xs(j, level="jump").loc[bs]
        ax.errorbar(np.array(bs) + dx, d["pnl_dollars"], yerr=d["ci"], color=color, marker="o", ms=6, elinewidth=1.2)
        ax.annotate(name, (bs[0] + dx, d["pnl_dollars"].iloc[0]), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", weight="bold")
    ax.axhline(0, color=INK, lw=1)
    ax.set(xlabel="B (spread width)   ·   bars are 95% intervals", ylabel="profit per game ($)", xticks=bs, xlim=(.24, 1.54))
    return svg(fig)


# Made-up curves for the dynamic pages: they show the method, they are not measured.
FEE = .4
MOODS = {  # name: (fill chance at h = 0, how fast it falls with h, expected loss at h)
    "Calm": (.10, 3., lambda h: 4. + 0 * h),
    "Jumpy": (.16, 5., lambda h: 9. + 0 * h),
    "Just after a jump": (.16, 6., lambda h: h + 2.)}


def expected(mood: str, h):
    """(fill chance, cents kept per fill, expected cents per second) at half-spread h."""
    a, k, loss = MOODS[mood]
    fill, kept = a * np.exp(-np.asarray(h, dtype=float) / k), h - loss(h) - FEE
    return fill, kept, fill * kept


def fig_optimize() -> str:
    h, grid = np.linspace(1, 20, 400), np.arange(1, 21)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.35), sharey=True)
    for ax, mood in zip(axes, MOODS):
        ax.plot(h, expected(mood, h)[2], color=ORANGE)
        ax.axhline(0, color=INK, lw=1)
        e = expected(mood, grid)[2]
        best = grid[e.argmax()]
        if e.max() > 0:
            ax.plot(best, e.max(), "D", ms=8, color=INK)
            ax.text(best, e.max() + .014, f"best h = {best}¢", ha="center", weight="bold")
        else:
            ax.text(10.5, .014, "never above zero:\ndon't quote", ha="center", weight="bold")
        ax.set_title(mood, loc="left", fontsize=10, weight="bold")
        ax.set(xlabel="half-spread h (¢)", xlim=(1, 20), ylim=(-.15, .1), xticks=[1, 5, 10, 15, 20])
    axes[0].set_ylabel("expected profit (¢)")
    fig.tight_layout(w_pad=1.2)
    return svg(fig)


# ------------------------------------------------------------------ worked example

def worked(params: qt.Params) -> dict:
    s = qt.MarketState(p_market=62, best_bid=61, best_ask=63, p_model=66, secs_left=300, position=30)
    c, h = qt.center(s, params), qt.half_spread(s, params)
    q = qt.quote(s, params)
    return {"c": c, "sens": 100 * float(basket_sensitivity(.62, 300, params.sigma)), "h": h,
            "lean": qt.skewed_center(c, h, 30, params) - c, "c2": qt.skewed_center(c, h, 30, params),
            "bid": q.bid, "ask": q.ask}


CSS = """
@page { size: Letter; margin: 0.6in 0.75in }
* { box-sizing: border-box } body { font: 10.5pt/1.45 "Segoe UI"; color:#191919; margin:0 }
h1 { font-size: 22pt; margin: 0 0 2pt } h2 { font-size: 14.5pt; margin: 0 0 5pt; border-bottom: 2px solid #191919; padding-bottom: 3pt }
h3 { font-size: 11.5pt; margin: 12pt 0 3pt } p { margin: 0 0 6pt } .sub, .cap { color:#666; font-size: 9pt }
.page { break-after: page } .page:last-child { break-after: auto }
.box { break-inside: avoid; margin-bottom: 12pt }
img { display:block; width: 6.6in; margin: 4pt auto }
table { border-collapse: collapse; width: 100%; font-size: 9.5pt; margin: 5pt 0 8pt }
th { text-align:left; color:#666; font-weight:600; border-bottom: 1.5px solid #191919; padding: 3pt 5pt }
td { border-bottom: 1px solid #ddd; padding: 4pt 5pt; vertical-align: top } tr { break-inside: avoid }
.n { text-align:right; white-space: nowrap } .sym { font: italic 600 12pt Cambria; white-space: nowrap }
.eq { font: 13pt Cambria, serif; text-align:center; margin: 5pt 0 7pt } .eq b { color:#b8460f }
.flow { display:flex; gap: 5pt; margin: 8pt 0 10pt } .flow div { flex:1; border:1.2px solid #191919; border-radius:6px; padding:5pt 6pt; font-size:8.8pt; line-height:1.3 }
.flow div b { display:block; font-size: 10pt } .flow .io { border-color:#257de0 } .flow i { color:#b8460f; font: italic 600 10pt Cambria }
.note { border-left: 4px solid #257de0; background:#f1f6fd; padding: 6pt 9pt; margin: 8pt 0; break-inside: avoid }
.warn { border-left-color:#f47230; background:#fef4ee } ul { margin: 2pt 0 6pt; padding-left: 16pt } li { margin-bottom: 2.5pt }
.cur { background:#fef1ea } .wid { background:#e8f8f4 }
"""


def page(*parts: str) -> str:
    return '<div class="page">' + "".join(parts) + "</div>"


def build() -> str:
    game, plays, trades = load_game()
    s = sweep()
    a, b = worked(NOW), worked(WIDE)
    guard, pulled = fig_guard(plays, trades)
    q4, q4_fills = fig_game(game, plays, trades)
    cell = lambda B, J: s.loc[(B, J)]
    money = lambda x: f"{'+' if x >= 0 else '−'}${abs(x):.2f}"
    rows = "".join(
        f"<tr><td>{B:.1f}</td>" + "".join(
            f'<td class="n {"cur" if (B, J) == (.6, 2.) else "wid" if (B, J) == (1., 5.) else ""}">{money(cell(B, J).pnl_dollars)} ± {cell(B, J).ci:.2f}</td><td class="n">{cell(B, J).fills:.1f}</td>'
            for J in (2., 5.)) + "</tr>" for B in (.3, .6, .8, 1.0, 1.5))

    p1 = page(
        "<h1>Our quoting rule and its parameters</h1>",
        '<p class="sub">ECE 473 · Market making on Kalshi NBA games · team explainer, December 12, 2026 · replaces the starting guesses in QuotingRule_Explainer.pdf (Nov 16)</p>',
        '<p>Every second of a game, the bot decides a price to <b>buy</b> at (the bid) and a price to <b>sell</b> at (the ask). '
        'It follows the same five steps each time. The <b style="color:#b8460f">orange letters</b> are the parameters: numbers we choose.</p>',
        """<div class="flow"><div class="io"><b>Inputs</b>Kalshi's price, our model, game clock, what we hold</div>
        <div><b>1. Center</b>What's it worth?<br><i>w</i></div><div><b>2. Width</b>How far away do we quote?<br><i>A, B, σ</i></div>
        <div><b>3. Lean</b>Holding too much?<br><i>Q</i></div><div><b>4. Guard</b>Did the price just jump?<br><i>J, T</i></div>
        <div><b>5. Round</b>Whole cents<br><i>edge, size</i></div><div class="io"><b>Output</b>a bid and an ask, or nothing</div></div>""",
        """<table><tr><th style="width:19%">Step</th><th>Formula</th></tr>
        <tr><td>1. Center</td><td class="eq" style="text-align:left">c = <b>w</b> · p<sub>model</sub> + (1 − <b>w</b>) · p<sub>market</sub></td></tr>
        <tr><td>2. Half-spread</td><td class="eq" style="text-align:left">h = max( 1¢, <b>A</b> + <b>B</b> · sensitivity )</td></tr>
        <tr><td>3. Lean</td><td class="eq" style="text-align:left">c′ = c − (position / <b>Q</b>) · h</td></tr>
        <tr><td>4. Guard</td><td class="eq" style="text-align:left">price moved ≥ <b>J</b> within 2 s → no quotes for <b>T</b> seconds</td></tr>
        <tr><td>5. Round</td><td class="eq" style="text-align:left">bid = ⌊c′ − h⌋ &nbsp;&nbsp; ask = ⌈c′ + h⌉</td></tr></table>""",
        f"""<h3>The parameters</h3><table><tr><th>Symbol</th><th>What it controls</th><th class="n">Current</th><th>If we raise it</th><th>How we chose it</th></tr>
        <tr><td class="sym">w</td><td>Trust in our model vs Kalshi's price</td><td class="n">{NOW.w:g}</td><td>Quotes move toward our model</td><td>Tuned: 0, 0.1, 0.2, 0.4</td></tr>
        <tr><td class="sym">B</td><td>How much the spread reacts to basket size</td><td class="n">{NOW.b:g}</td><td>Wider quotes: fewer, better trades</td><td>Tuned: 0.1 to 1.5</td></tr>
        <tr><td class="sym">J</td><td>Price jump that trips the guard</td><td class="n">{NOW.jump:g}¢</td><td>Guard trips less often</td><td>Tuned: 2, 3, 5¢</td></tr>
        <tr><td class="sym">T</td><td>How long the guard stays on</td><td class="n">{NOW.cooldown:g} s</td><td>Longer pauses</td><td>Tuned: 10, 15, 20 s</td></tr>
        <tr><td class="sym">A</td><td>Base half-spread, before B</td><td class="n">{NOW.a:g}¢</td><td>Wider quotes all game</td><td>Set by hand</td></tr>
        <tr><td class="sym">Q</td><td>Most contracts we'll hold</td><td class="n">{NOW.q_max}</td><td>Bigger positions, weaker lean</td><td>Set by hand</td></tr>
        <tr><td class="sym">size</td><td>Contracts per quote</td><td class="n">{NOW.size}</td><td>Bigger trades</td><td>Set by hand</td></tr>
        <tr><td class="sym">edge</td><td>Stop quoting this close to 0¢ or 100¢</td><td class="n">{NOW.edge:g}¢</td><td>Stop earlier in decided games</td><td>Set by hand</td></tr>
        <tr><td class="sym">σ</td><td>How swingy NBA games are</td><td class="n">{NOW.sigma:g}</td><td>Each basket counts for less</td><td>Measured from Kalshi's prices</td></tr></table>""")

    p2 = page(
        "<h2>Steps 1 and 2: where to quote, and how wide</h2>",
        '<div class="box"><h3>Step 1. Center: <i>w</i> blends two opinions</h3>', fig_center(),
        "<p>We lean toward Kalshi because its price is as accurate as our model and much faster: our NBA feed shows a basket about 13 seconds late, and Kalshi has mostly moved by then. "
        "Right after a price jump our model still has the old score, so the center uses Kalshi's price alone until the feed catches up.</p></div>",
        '<div class="box"><h3>Step 2. Width: <i>B</i> scales with how much a basket matters</h3>'
        "<p><b>Sensitivity</b> is how many cents one 2-point basket would move the price right now. It's small early or in a blowout, and large late in a close game.</p>",
        '<p class="eq">sensitivity = ½ [ Φ(z + d) − Φ(z − d) ], &nbsp; z = Φ<sup>−1</sup>(p<sub>market</sub>), &nbsp; d = 2 / ( <b>σ</b> √(time left / 48 min) )</p>'
        '<p class="cap">Φ is the normal curve\'s cumulative probability. In words: turn the price into a z-score, shift it by one basket, and turn it back into a price.</p>',
        fig_width(),
        '<p class="cap"><b>Half-spread in a game that stays tied.</b> Each line is the distance from our center to each quote. All three widen on their own late in the game; B sets how strongly.</p></div>',
        '<div class="note"><b>Why width protects us.</b> If a basket moves the price 4¢ and our quote sits 5¢ away, that basket can\'t reach our quote. The cost is fewer trades.</div>')

    p3 = page(
        "<h2>Steps 3 to 5: lean, guard, round</h2>",
        '<div class="box"><h3>Step 3. Lean: <i>Q</i> pushes us back toward holding nothing</h3>', fig_skew(),
        '<p class="cap"><b>Diagram with h = 4¢ and Q = 100.</b> When we own contracts, both quotes drop, so people are more likely to buy from us. At +100 the ask sits right at the center and we stop bidding.</p></div>',
        '<div class="box"><h3>Step 4. Guard: <i>J</i> decides what counts as a jump, <i>T</i> how long we hide</h3>'
        "<p>A sudden move usually means something happened that our late feed hasn't shown us. The guard pulls both quotes, and a new jump restarts the timer.</p>",
        guard,
        f'<p class="cap"><b>Four real minutes from PHI @ CHI (Dec 26, 2025), 4th quarter.</b> A 2¢ guard reacts to small moves and keeps us out {pulled[2.]:.0f}% of this stretch. '
        f'A 5¢ guard reacts only to big ones: {pulled[5.]:.0f}%.</p></div>',
        '<div class="box"><h3>Step 5. Round and check</h3><ul><li>The bid rounds down and the ask rounds up, so rounding never narrows the spread.</li>'
        f"<li>Our bid stays below the best ask and our ask above the best bid, so we never trade at the higher taker fee.</li>"
        f"<li>No quotes when the price is below {NOW.edge:g}¢ or above {100 - NOW.edge:g}¢.</li></ul></div>")

    r = lambda name, fa, fb: f'<tr><td>{name}</td><td class="cur">{fa}</td><td class="wid">{fb}</td></tr>'
    neg = lambda x: f"{x:.1f}".replace("-", "−")
    p4 = page(
        "<h2>The same moment under two settings</h2>",
        "<p>4th quarter, <b>5:00 left</b>. Kalshi is at <b>62¢</b> (61 bid, 63 ask), our model says <b>66¢</b>, we hold <b>30</b> contracts, and the price hasn't jumped lately. "
        "The <b>wider candidate</b> is a setting that did better on the training games. It isn't final.</p>",
        '<table><tr><th style="width:17%">Step</th><th>Current (B = 0.6, J = 2¢)</th><th>Wider candidate (B = 1.0, J = 5¢)</th></tr>',
        r("1. Center", f"0.4 × 66 + 0.6 × 62 = <b>{a['c']:.1f}¢</b>", f"same: <b>{b['c']:.1f}¢</b>"),
        r("2. Half-spread", f"0.5 + 0.6 × {a['sens']:.1f} = <b>{a['h']:.1f}¢</b>", f"0.5 + 1.0 × {b['sens']:.1f} = <b>{b['h']:.1f}¢</b>"),
        r("3. Lean", f"−(30 / 100) × {a['h']:.1f} = {neg(a['lean'])}, so <b>{a['c2']:.1f}¢</b>", f"−(30 / 100) × {b['h']:.1f} = {neg(b['lean'])}, so <b>{b['c2']:.1f}¢</b>"),
        r("4. Guard", "no recent jump: quote", "no recent jump: quote"),
        r("5. Round", f"<b>buy at {a['bid']}¢, sell at {a['ask']}¢</b>", f"<b>buy at {b['bid']}¢, sell at {b['ask']}¢</b>"), "</table>",
        '<div class="box"><h3>A real 4th quarter: PHI @ CHI, Dec 26, 2025</h3>', q4,
        '<p class="cap"><b>Blue:</b> Kalshi\'s price. <b>Colored band:</b> from our bid to our ask; gaps are where the guard or the 3¢/97¢ limit stopped us. '
        '<b>▲</b> we bought, <b>▼</b> we sold (simulated, conservative fills; some markers overlap). One game shows how the rule behaves, not which setting is better.</p></div>')

    p5 = page(
        "<h2>What the parameters did on the training games</h2>",
        "<p>Profit per game over <b>792 training games</b> (Apr 2025 to Jan 2026), with our 12.9 s feed delay and conservative fills. Here w = 0.4 and T = 15 s; only B and J change.</p>",
        fig_sweep(s),
        '<table><tr><th>B</th><th class="n">J = 2¢: profit per game</th><th class="n">fills</th><th class="n">J = 5¢: profit per game</th><th class="n">fills</th></tr>', rows, "</table>",
        '<p class="cap">Orange cell: current setting. Green cell: wider candidate. "Fills" is trades per game.</p>',
        "<ul><li><b>B matters most.</b> Going from narrow to wide takes us from losing dollars per game to about break-even or slightly above.</li>"
        "<li><b>The best J depends on B.</b> With B = 0.6, a 5¢ guard does worse than a 2¢ guard. With B = 1.0, it does better: the wide spread already protects us, so a touchy guard mostly blocks good trades.</li>"
        "<li><b>Wider means fewer trades.</b> We had required at least 15 fills per game so the bot stays active. That's why the current setting is B = 0.6.</li></ul>",
        f'<div class="note warn"><b>Don\'t quote the +${cell(1., 5.).pnl_dollars:.2f} as a result.</b> It was the best of the first 568 settings we tried, on the same games used to choose it. On the 580 test games the current setting lost <b>$2.22 ± 0.97</b> per game, '
        f"compared with {money(cell(.6, 2.).pnl_dollars)} in training. The wider candidate has never been run on new games.</div>",
        # from a separate extended sweep on the same 792 training games (Dec 12, 2026), not saved in the repo
        '<div class="note"><b>The search isn\'t finished.</b> Trying higher values on the same training games did a little better still: <i>w</i> = 1.0, <i>B</i> = 1.25 and no guard made +$1.50 ± 0.96. '
        "That isn't clearly better than the candidate (+$0.67 ± 0.71 a game). It also relies entirely on our model, and the model's advantage in training didn't hold up on the test games.</div>")

    grid = np.arange(1, 21)
    best = int(grid[expected("Calm", grid)[2].argmax()])
    sign = lambda x, d: f"{x:+.{d}f}".replace("-", "−") + "¢"
    choices = "".join(
        f'<tr{" class=cur" if h == best else ""}><td>{h}¢{" (best)" if h == best else ""}</td><td class="n">{100 * fill:.1f}%</td>'
        f'<td class="n">{sign(kept, 1)}</td><td class="n">{sign(e, 3)}</td></tr>'
        for h in (3, 5, best, 12) for fill, kept, e in [expected("Calm", h)])

    p6 = page(
        "<h2>Dynamic parameters: solve for the best spread every second</h2>",
        "<p>Today <i>w</i>, <i>B</i>, <i>J</i> and <i>T</i> are the same all game, every game. The quotes move only because the inputs move. "
        "<b>The proposal:</b> stop fixing <i>B</i> and <i>J</i>, and have the bot ask one question every second: "
        "<b>which spread has the highest expected profit right now?</b></p>",
        '<p class="eq">choose h to maximize &nbsp; <b>P(fill | h, state)</b> × [ h − <b>loss(h, state)</b> − fee ]</p>',
        """<table><tr><th style="width:21%">Piece</th><th>In words</th></tr>
        <tr><td>P(fill | h, state)</td><td>The chance someone trades with us this second. A wider spread means a lower chance.</td></tr>
        <tr><td>loss(h, state)</td><td>How far the price usually moves against us in the 60 seconds after a fill like this one.</td></tr>
        <tr><td>state</td><td>What the bot knows now: <b>basket sensitivity</b>, <b>seconds since the last jump</b>, and <b>v</b>.</td></tr>
        <tr><td>v</td><td>Recent price movement ÷ expected price movement. Above 1 means jumpier than the score and clock suggest. The current rule ignores this.</td></tr></table>""",
        '<div class="box"><h3>As conditions change, the best spread moves by itself</h3>', fig_optimize(),
        '<p class="cap"><b>Illustration with made-up curves, not results.</b> The bot picks the top of the curve. When the market gets jumpier, the top moves to a wider spread. '
        "Right after a jump, every spread is expected to lose money, so the bot posts nothing.</p></div>",
        """<h3>What happens to each parameter</h3><table><tr><th style="width:15%">Parameter</th><th style="width:25%">Today</th><th>With the optimization</th></tr>
        <tr><td><i>A</i>, <i>B</i></td><td>Fixed width formula</td><td><b>Replaced.</b> The best h is solved for directly.</td></tr>
        <tr><td><i>J</i>, <i>T</i></td><td>Fixed trigger and pause</td><td><b>Replaced.</b> The bot stays out whenever no spread has positive expected profit.</td></tr>
        <tr><td><i>w</i>, <i>Q</i></td><td>Center and lean</td><td><b>Kept as they are</b>, so we change one thing at a time.</td></tr>
        <tr><td><i>size</i>, <i>edge</i>, <i>σ</i></td><td>Order size, price limits, swinginess</td><td><b>Kept as they are.</b></td></tr></table>""")

    p7 = page(
        "<h2>How it runs inside the simulation</h2>",
        "<h3>Before the simulation: learn the two curves</h3>",
        "<p>Go through every second of the training games and try every h from 1¢ to 20¢. Would a real trade have filled us? Where was the price 60 seconds later? "
        "Averaging the answers by state gives the fill curve and the loss curve. This uses far more data than our own 5 to 15 fills per game.</p>",
        "<h3>During the simulation: repeat every second</h3>",
        """<div class="flow"><div class="io"><b>1. Read</b>price, clock, time since a jump, v</div>
        <div><b>2. Look up</b>fill chance and loss for h = 1 to 20¢</div><div><b>3. Solve</b>expected profit for each h; take the best</div>
        <div><b>4. Quote</b>bid and ask at that h, or nothing if best ≤ 0</div><div><b>5. Check fills</b>did a real trade reach our price?</div>
        <div class="io"><b>6. Update</b>position and cash, then next second ↺</div></div>""",
        f"""<div class="box"><h3>One second, worked through (the "Calm" curve, made-up numbers)</h3>
        <table><tr><th>Half-spread h</th><th class="n">Chance of a fill</th><th class="n">Kept per fill</th><th class="n">Expected profit</th></tr>{choices}</table>
        <p class="cap">"Kept per fill" is h minus the expected loss (4¢) and the fee ({FEE:g}¢). Expected profit is the two middle columns multiplied. Too tight and each fill loses money; too wide and nobody trades.</p></div>""",
        """<h3>What updates, and when</h3><table><tr><th style="width:22%">When</th><th>What changes</th></tr>
        <tr><td><b>Every second</b></td><td>The state, and so the best h. This is the dynamic part.</td></tr>
        <tr><td><b>Between games</b> (optional, later)</td><td>The curves, refitted on <b>earlier games only</b>, so the bot keeps up as the market changes.</td></tr>
        <tr><td><b>Never during a game</b></td><td>The curves. A handful of fills is mostly luck, so the bot shouldn't learn from them live.</td></tr></table>""",
        """<div class="note"><b>How we'll know if it works</b><ul style="margin-bottom:0">
        <li>Learn the curves on some training games and score on others. The bot never sees the future.</li>
        <li>It has to beat the best <b>fixed</b> setting on those games, at the same minimum number of fills, by more than the margin of error. If it doesn't, we keep the fixed rule and report that.</li>
        <li>Lock the whole method before running it on this season's games, and run that test once.</li></ul></div>
        <div class="note warn"><b>Status: a proposal.</b> Nothing on these two pages has been built or tested. Still to decide: how far back v looks (5 minutes to start) and the minimum fills per game (5 to start).</div>""")
    return f'<!doctype html><html><head><meta charset="utf-8"><title>Our quoting rule and its parameters</title><style>{CSS}</style></head><body>{p1}{p2}{p3}{p4}{p5}{p6}{p7}</body></html>'


if __name__ == "__main__":
    qt.run_unit_tests()
    html = Path(tempfile.mkdtemp()) / "rule.html"
    html.write_text(build(), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT}", html.as_uri()],
                   check=True, capture_output=True)
    print(f"saved {OUT}")
