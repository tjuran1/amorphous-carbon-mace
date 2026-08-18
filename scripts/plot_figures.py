"""
Figures for the amorphous-carbon melt-quench study.

Produces three files in results/figures/:
    sp3_comparison.png   sp3 fraction vs density, against the paper
    rdf.png              radial distribution functions
    adf.png              angular distribution functions

REFERENCE DATA
--------------
Deringer & Csanyi (2017) states exactly one sp3 number in its text: roughly
70% for DFT-LDA at rho = 3.0 g/cm3. Every other reference value below was read
off Figure 10 by eye and is labelled as such in the plot legend. These are
figure readings, not published numbers.

Usage:
    python scripts/plot_figures.py
"""

import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read
from ase.neighborlist import neighbor_list

DATA = "results/final"
OUT = "results/figures"
DENSITIES = [1.5, 2.0, 2.5, 3.0, 3.5]
CUTOFF = 1.85

# Read off Fig. 10 by eye -- verify with a digitiser before citing.
PAPER_DFT_STATED = {3.0: 70.0}          # stated in the paper's text
PAPER_DFT = {1.5: 9.0, 2.0: 19.0, 2.5: 32.0, 3.0: 69.0, 3.5: 93.0}
PAPER_GAP = {1.5: 5.5, 2.0: 13.0, 2.5: 27.0, 3.0: 57.5, 3.5: 84.5}

INK, MUTED, RULE = "#14181A", "#5F6A6B", "#CBD1C9"
MINE, DFT_C, GAP_C = "#B45309", "#1F3A63", "#C1272D"
SERIES = {1.5: "#E8A33D", 2.0: "#3FA796", 2.5: "#1F3A63",
          3.0: "#8B3A62", 3.5: "#4A4A4A"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def files_for(rho):
    return sorted(glob.glob(os.path.join(DATA, f"final_rho{rho}_r*.xyz")))


def sp3_fraction(atoms, cutoff=CUTOFF):
    c = np.bincount(neighbor_list("i", atoms, cutoff), minlength=len(atoms))
    return 100 * (c == 4).sum() / len(atoms)


def rdf(atoms, rmax=6.0, nbins=200):
    d = neighbor_list("d", atoms, rmax)
    counts, edges = np.histogram(d, bins=nbins, range=(0, rmax))
    r = 0.5 * (edges[1:] + edges[:-1])
    dr = edges[1] - edges[0]
    nd = len(atoms) / atoms.get_volume()
    return r, counts / (len(atoms) * nd * 4 * np.pi * r ** 2 * dr)


def adf(atoms, cutoff=CUTOFF, nbins=120):
    i, _, D = neighbor_list("ijD", atoms, cutoff)
    ang = []
    for a in range(len(atoms)):
        v = D[i == a]
        if len(v) < 2:
            continue
        v = v / np.linalg.norm(v, axis=1)[:, None]
        for p in range(len(v)):
            for q in range(p + 1, len(v)):
                ang.append(np.degrees(np.arccos(np.clip(v[p] @ v[q], -1, 1))))
    hist, edges = np.histogram(ang, bins=nbins, range=(0, 180), density=True)
    return 0.5 * (edges[1:] + edges[:-1]), hist


# ------------------------------------------------- sp3 vs density
def figure_sp3():
    mean, sd, pts = [], [], []
    for rho in DENSITIES:
        vals = [sp3_fraction(read(f)) for f in files_for(rho)]
        mean.append(np.mean(vals))
        sd.append(np.std(vals, ddof=1))
        pts.append(vals)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    for rho, vals in zip(DENSITIES, pts):
        ax.scatter([rho] * len(vals), vals, s=14, color=MINE,
                   alpha=0.30, zorder=2, linewidths=0)

    xs = sorted(PAPER_DFT)
    ax.plot(xs, [PAPER_DFT[x] for x in xs], "s--", ms=7, lw=1.2, color=DFT_C,
            mec=INK, mew=0.6, alpha=0.9, zorder=3,
            label="DFT-LDA - read off Fig. 10")
    xs = sorted(PAPER_GAP)
    ax.plot(xs, [PAPER_GAP[x] for x in xs], "o--", ms=7, lw=1.2, color=GAP_C,
            mec=INK, mew=0.6, alpha=0.9, zorder=3,
            label="GAP (carbon-specific) - read off Fig. 10")

    ax.errorbar(DENSITIES, mean, yerr=sd, marker="D", ms=8, lw=2.0, capsize=4,
                capthick=1.4, color=MINE, mec="#5C2A05", mew=1.0, zorder=4,
                label="MACE-MP (MPA-0), this work - mean +/- sd, n = 3")

    for rho, v in PAPER_DFT_STATED.items():
        ax.plot([rho], [v], "s", ms=10, color=DFT_C, mec=INK, mew=0.8, zorder=5,
                label="DFT-LDA at rho = 3.0 - stated in the paper's text")

    ax.annotate("this work tracks their\ncarbon-specific GAP",
                xy=(3.25, 72), xytext=(1.62, 62), fontsize=9, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9,
                                connectionstyle="arc3,rad=-0.2"))

    ax.set_xlabel("Density (g cm$^{-3}$)")
    ax.set_ylabel("sp$^3$ count (%)")
    ax.set_xlim(1.3, 3.7)
    ax.set_ylim(-3, 100)
    ax.set_xticks(DENSITIES)
    ax.grid(axis="y", color=RULE, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.text(0.985, 0.03,
            "343 atoms - 1.85 A cutoff - 3 replicas per density\n"
            "Reference series read off Fig. 10 of Deringer & Csanyi (2017)",
            transform=ax.transAxes, ha="right", fontsize=7.5,
            color=MUTED, linespacing=1.5)

    fig.savefig(os.path.join(OUT, "sp3_comparison.png"))
    plt.close(fig)
    return mean, sd


# ------------------------------------------------- RDF and ADF
def figure_stacked(kind):
    fig, ax = plt.subplots(figsize=(6, 6))
    for k, rho in enumerate(DENSITIES):
        curves = []
        for f in files_for(rho):
            atoms = read(f)
            x, y = rdf(atoms) if kind == "rdf" else adf(atoms)
            curves.append(y)
        y = np.mean(curves, axis=0)
        ax.plot(x, y / y.max() * 0.9 + k, color=SERIES[rho], lw=1.6)
        ax.axhline(k, color="0.85", lw=0.6)
        xt = 5.4 if kind == "rdf" else 158
        ax.text(xt, k + 0.55, f"{rho} g cm$^{{-3}}$",
                color=SERIES[rho], fontsize=9.5)

    if kind == "rdf":
        ax.axvspan(1.7, 2.0, color="0.92", zorder=0)
        ax.set_xlabel("r (A)")
        ax.set_ylabel("g(r)  (offset)")
        ax.set_xlim(0.8, 6)
    else:
        for xv, lab in [(109.5, "109.5 deg"), (120, "120 deg")]:
            ax.axvline(xv, color="0.5", ls="--", lw=0.8)
        ax.set_xlabel("Angle (deg)")
        ax.set_ylabel("ADF  (offset)")
        ax.set_xlim(30, 180)

    ax.set_yticks([])
    fig.savefig(os.path.join(OUT, f"{kind}.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mean, sd = figure_sp3()
    figure_stacked("rdf")
    figure_stacked("adf")
    print(f"figures written to {OUT}/")
    for rho, m, s in zip(DENSITIES, mean, sd):
        print(f"  rho {rho}: sp3 = {m:.1f} +/- {s:.1f} %")
