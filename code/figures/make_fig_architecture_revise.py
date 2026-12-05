"""Layered architecture of the security-aware framework (earlier schematic).

Conceptual schematic, not produced from simulation output. Figure 2 of the
article is drawn by make_fig_architecture_schematic.py; this script is kept
because Figure 2 takes its content from it.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C = {"ground": "#dbeafe", "fleet": "#dcfce7", "decision": "#fef3c7",
     "sec": "#fee2e2", "edge": "#334155"}


def box(ax, x, y, w, h, text, fc, fs=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec=C["edge"], lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, weight=weight, linespacing=1.45)


def arrow(ax, p1, p2, style="-|>", ls="-", color=None, lw=1.3, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, linestyle=ls,
                                 color=color or C["edge"], lw=lw,
                                 mutation_scale=13,
                                 connectionstyle=f"arc3,rad={rad}"))


fig, ax = plt.subplots(figsize=(11, 8.4))
# Top of the objectives box sits at y = 8.05; 8.2 leaves a thin margin now
# that the embedded title is gone.
ax.set_xlim(0, 10); ax.set_ylim(0, 8.2); ax.axis("off")

# ---------------------------------------------------------------- layer 1
ax.text(0.15, 1.62, "Layer 1\nsurviving WSN", fontsize=9, weight="bold",
        color="#1e3a8a", va="center")
box(ax, 1.5, 0.35, 2.4, 1.15,
    "surviving sensor nodes\n$N$ = 120, priority 1–5\nanomaly statistic $z_i$",
    C["ground"])
box(ax, 4.3, 0.35, 2.3, 1.15,
    "rendezvous points\n$M$ = 30 (20 % destroyed,\n15 % jammed)", C["ground"])
box(ax, 7.0, 0.35, 2.5, 1.15,
    "adversary\nspoofing + jamming\n(held-out realisations)", C["sec"])
arrow(ax, (3.9, 0.92), (4.3, 0.92))
arrow(ax, (7.0, 0.75), (6.6, 0.75), color="#b91c1c", ls="--")

# ---------------------------------------------------------------- layer 2
ax.text(0.15, 3.6, "Layer 2\nUAV fleet + FANET", fontsize=9, weight="bold",
        color="#166534", va="center")
box(ax, 1.5, 2.35, 3.1, 1.5,
    "air-to-ground link\nAl-Hourani LoS/NLoS, 2.4 GHz\n"
    "rate = $B\\log_2(1+\\mathrm{SINR})$\nTDMA within hover $h_m$", C["fleet"])
box(ax, 5.0, 2.35, 4.5, 1.5,
    "FANET, $K$ = 4 UAVs — air-to-air links, range 3.1 km\n"
    "multi-hop reachability to base, measured at collection instants\n"
    "→ latency surrogate $T_{\\mathrm{val}}$ = diameter × hop delay\n"
    "→ DISCONNECTED regime when no path to base", C["fleet"])
arrow(ax, (4.6, 3.1), (5.0, 3.1))
arrow(ax, (2.6, 2.35), (2.6, 1.5), style="<|-|>")
ax.text(2.72, 1.93, "reports", fontsize=8, color=C["edge"])

# ---------------------------------------------------------------- layer 3
ax.text(0.15, 5.9, "Layer 3\ndecision", fontsize=9, weight="bold",
        color="#92400e", va="center")
box(ax, 1.5, 4.55, 3.6, 2.15,
    "OUTER LOOP — Enhanced NSGA-III\n\n"
    "chromosome $N+5M$:\nsensor→RP · tour · hover\n"
    "$\\tau_m$ detection threshold\n$k_m$ re-auth budget\n"
    "$u_m$ RP→UAV assignment", C["decision"])
box(ax, 5.5, 5.45, 4.0, 1.25,
    "INNER LOOP — per-UAV DQN\nstate: link, $z$, AoI, energy, RP suspicion, $k$\n"
    "stay | transmit | re-auth | offload   (historical: 4 actions)\n"
    "corrected engine: offload MERGED with transmit \u2192 3 effective\n"
    "admits locally when disconnected", C["decision"])
box(ax, 5.5, 4.55, 4.0, 0.72,
    "ADMISSIBILITY STATISTIC \u2014 not a protocol\n"
    "computed over the RPs the plan uses, reachable only\n"
    "no messages, no votes, no ledger",
    C["sec"])
arrow(ax, (5.1, 6.05), (5.5, 6.05))
arrow(ax, (5.1, 4.86), (5.5, 4.86))
arrow(ax, (7.5, 5.45), (7.5, 5.17), style="<|-|>")
ax.text(7.62, 5.31, "trust verdicts", fontsize=7.5, color=C["edge"],
        va="center")
arrow(ax, (3.3, 4.55), (3.3, 3.85), style="<|-|>")
ax.text(3.42, 4.18, "plan / feedback", fontsize=8, color=C["edge"])

# ---------------------------------------------------------------- objectives
box(ax, 1.5, 7.0, 8.0, 1.05,
    "$f_1$ response time (AoI, s)   ·   $f_2$ operational cost (\\$)   ·   "
    "$f_3$ −surveillance accuracy\n"
    "$f_4$ −cyber-resilience = −min($s_1$ detection, $s_2$ integrity, "
    "$s_3$ admissibility)   ·   $f_5$ energy (J)\n"
    "constraints: per-drone energy ($K$) + QoS lateness (1)",
    "#f1f5f9", fs=9.5, weight="bold")
arrow(ax, (5.5, 6.7), (5.5, 7.0))

# No embedded title: the LaTeX caption carries it.

fig.tight_layout()
fig.savefig("figures/fig_architecture_revised.png", dpi=300)
print("  saved figures/fig_architecture.png")
