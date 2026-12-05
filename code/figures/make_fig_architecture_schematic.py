#!/usr/bin/env python3
"""Figure 2 of the article: the three-layer architecture, as a vector PDF.

Redraws, in the layout and colours of the illustration chosen by the authors
on 2026-11-20 (architecture_minimaliste.png, 1536 x 1024 px, kept in
04_figures/candidats_3_15km/), the content of the earlier schematic
02_scripts/moteur/etape2/make_fig_architecture_revise.py, with the notation
of the text: the re-authentication budget is b_m (Table 1), and the
air-to-air range is R_F = 3145.6 m, i.e. 3.15 km.

    python make_fig_architecture_schematic.py [--out FOLDER] [--png FILE]

Writes FOLDER/fig_architecture_schematic.pdf (default: 04_figures of the
project). Drawn 9 in wide for a full-text-width figure (6.55 in in the
elsarticle 3p layout), so that body text prints at about 6.7 pt. The PDF
carries no creation date: the same matplotlib and fonts give the same bytes.
--png also writes a 600 dpi preview.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",      # shipped with matplotlib: same font everywhere
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,                # TrueType fonts embedded in the PDF
})

INK, NAVY, TEAL, TAG_BG = "#111827", "#1f2a44", "#0f6b5e", "#e2f0ec"
FS_HEAD, FS_BODY, FS_TAG, FS_NOTE = 9.8, 9.2, 10.2, 8.8
STEP = 0.205                            # line pitch of body text, inches
HEAD = 0.40                             # heading band of a box, inches

W = 9.0
# vertical stack, bottom to top (inches)
Y_L1 = (0.06, 1.01)                     # layer 1 boxes (2 lines)
Y_L2 = (1.39, 2.75)                     # layer 2 boxes (up to 4 lines)
Y_ADM = (3.13, 4.08)                    # admissibility statistic (2 lines)
Y_INN = (4.38, 5.95)                    # inner loop (5 lines)
Y_OBJ = (6.20, 6.95)                    # objectives and constraints (3 lines)
H = 7.01
XL0, XL1 = 1.28, 4.62                   # left column
XR0, XR1 = 5.00, 8.95                   # right column

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.canvas.draw()
REND = fig.canvas.get_renderer()


def width_of(t) -> float:
    return t.get_window_extent(renderer=REND).width / fig.dpi


def frame(x0, x1, y0, y1, fc="white", ec=NAVY, lw=1.4):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.035",
                                fc=fc, ec=ec, lw=lw))


def box(x0, x1, y, head, lines, step=STEP):
    """White box: bold heading over a teal rule, body lines centred below."""
    y0, y1 = y
    frame(x0, x1, y0, y1)
    xc = (x0 + x1) / 2
    yh = y1 - 0.18
    t = ax.text(xc, yh, head, ha="center", va="center", fontsize=FS_HEAD,
                weight="bold", color=INK)
    half = width_of(t) / 2 + 0.05
    ax.plot([xc - half, xc + half], [yh - 0.14, yh - 0.14], color=TEAL, lw=1.3,
            solid_capstyle="butt")
    top, bottom = y1 - HEAD, y0 + 0.06
    first = (top + bottom) / 2 + step * (len(lines) - 1) / 2
    for i, line in enumerate(lines):
        ax.text(xc, first - i * step, line, ha="center", va="center",
                fontsize=FS_BODY, color=INK)


def tag(y, text, x0=0.05, x1=1.17):
    y0, y1 = y
    frame(x0, x1, y0, y1, fc=TAG_BG, ec=TAG_BG, lw=0.5)
    ax.text(x0 + 0.07, (y0 + y1) / 2, text, ha="left", va="center",
            fontsize=FS_TAG, weight="bold", color=TEAL, linespacing=1.2)


def arrow(p, q, both=False, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=10, lw=1.3, color=NAVY,
                                 linestyle=(0, (3, 2)) if dashed else "-",
                                 shrinkA=0, shrinkB=0))


def note(x, y, text):
    ax.text(x, y, text, ha="left", va="center", fontsize=FS_NOTE, color=INK)


def line_of_pieces(xc, y, parts):
    """One line made of differently styled pieces, centred on xc."""
    drawn = [ax.text(0, y, s, ha="left", va="center", **kw) for s, kw in parts]
    widths = [width_of(t) for t in drawn]
    x = xc - sum(widths) / 2
    for t, w in zip(drawn, widths):
        t.set_x(x)
        x += w


mid = lambda y: (y[0] + y[1]) / 2   # noqa: E731

# ------------------------------------------------------------ objectives
o0, o1 = Y_OBJ
frame(XL0, XR1, o0, o1)
ax.add_patch(FancyBboxPatch((XL0 + 0.03, o0 + 0.03), 1.24, o1 - o0 - 0.06,
                            boxstyle="round,pad=0,rounding_size=0.03",
                            fc=TAG_BG, ec="none"))
ax.text(XL0 + 0.12, mid(Y_OBJ), "Objectives &\nConstraints", ha="left", va="center",
        fontsize=FS_TAG, weight="bold", color=TEAL, linespacing=1.2)
xs = XL0 + 1.30
ax.plot([xs, xs], [o0 + 0.07, o1 - 0.07], color=TEAL, lw=1.5)
xc = (xs + XR1) / 2
body = dict(fontsize=FS_BODY, color=INK)
line_of_pieces(xc, mid(Y_OBJ) + STEP,
               [(r"$f_1$ Response time (AoI, s);   $f_2$ Operational cost (\$);   "
                 r"$f_3$ −Surveillance accuracy;", body)])
line_of_pieces(xc, mid(Y_OBJ),
               [(r"$f_4$ −Cyber-resilience = −min($s_1$ detection, $s_2$ integrity, "
                 r"$s_3$ admissibility);   $f_5$ Energy (J)", body)])
line_of_pieces(xc, mid(Y_OBJ) - STEP,
               [("Constraints:", dict(fontsize=FS_BODY, weight="bold", color=TEAL)),
                (r" per-drone energy ($K$) + QoS lateness (1)", body)])

# ------------------------------------------------------------ layer 3
Y_OUT = (Y_ADM[0], Y_INN[1])
tag((mid(Y_OUT) - 0.25, mid(Y_OUT) + 0.25), "Layer 3 —\nDecision")
box(XL0, XL1, Y_OUT, "OUTER LOOP / Enhanced NSGA-III",
    [r"Chromosome $N$ + 5$M$",
     "Sensor → RP · tour · hover",
     r"$\tau_m$ Detection threshold",
     r"$b_m$ Re-authentication budget",
     r"$u_m$ RP → UAV assignment"], step=0.36)
box(XR0, XR1, Y_INN, "INNER LOOP / Per-UAV DQN",
    [r"State: link, $z$, AoI, energy, RP suspicion, $k$",
     "Actions: stay · transmit · re-authenticate",
     "Offload merged with transmit",
     "(4 historical → 3 effective actions)",
     "Local admission when disconnected"])
box(XR0, XR1, Y_ADM, "ADMISSIBILITY STATISTIC",
    ["Computed over reachable RPs used by the plan",
     "Not a protocol: no messages, votes or ledger"])
arrow((XL1, mid(Y_INN)), (XR0, mid(Y_INN)))
arrow((XL1, mid(Y_ADM)), (XR0, mid(Y_ADM)))
arrow((6.95, Y_ADM[1]), (6.95, Y_INN[0]), both=True)
note(7.07, (Y_ADM[1] + Y_INN[0]) / 2, "Trust verdicts")
arrow(((XL1 + XR0) / 2, Y_INN[1]), ((XL1 + XR0) / 2, Y_OBJ[0]))

# ------------------------------------------------------------ layer 2
tag((mid(Y_L2) - 0.36, mid(Y_L2) + 0.36), "Layer 2 —\nUAV fleet +\nFANET")
box(XL0, XL1, Y_L2, "AIR-TO-GROUND LINK",
    ["Al-Hourani LoS/NLoS · 2.4 GHz",
     r"Rate = $B\,\log_2$(1 + SINR)",
     r"TDMA within hover $h_m$"])
box(XR0, XR1, Y_L2, "FANET",
    [r"$K$ = 4 UAVs · air-to-air range 3.15 km",
     "Multi-hop reachability to base at collection instants",
     r"Latency surrogate: $T_{\mathrm{val}}$ = diameter × hop delay",
     "Disconnected regime: no path to base"])
arrow((XL1, mid(Y_L2)), (XR0, mid(Y_L2)))
arrow((2.95, Y_L2[1]), (2.95, Y_OUT[0]), both=True)
note(3.07, (Y_L2[1] + Y_OUT[0]) / 2, "Plan / feedback")

# ------------------------------------------------------------ layer 1
tag((mid(Y_L1) - 0.36, mid(Y_L1) + 0.36), "Layer 1 —\nSurviving\nWSN")
S0, S1, P0, P1, A0, A1 = XL0, 3.73, 4.03, 6.38, 6.68, XR1
box(S0, S1, Y_L1, "SURVIVING SENSOR NODES",
    [r"$N$ = 120 · priority 1–5", r"Anomaly statistic $z_i$"])
box(P0, P1, Y_L1, "RENDEZVOUS POINTS",
    [r"$M$ = 30", "20% destroyed · 15% jammed"])
box(A0, A1, Y_L1, "ADVERSARY",
    ["Spoofing + jamming", "Held-out realisations"])
arrow((S1, mid(Y_L1)), (P0, mid(Y_L1)))
arrow((A0, mid(Y_L1)), (P1, mid(Y_L1)), dashed=True)
arrow((2.50, Y_L1[1]), (2.50, Y_L2[0]), both=True)
note(2.62, (Y_L1[1] + Y_L2[0]) / 2, "Reports")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "04_figures"))
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / "fig_architecture_schematic.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None, "Producer": None, "Creator": None})
    if a.png:
        fig.savefig(a.png, dpi=600)
    print(f"written {pdf}")
