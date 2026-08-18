"""
Structural analysis of the melt-quench results.

Computes, from the final 300 K frame of every structure:
  - coordination number within a 1.85 A cutoff (the paper's cutoff),
    binned into sp (2-fold), sp2 (3-fold) and sp3 (4-fold) fractions
  - the radial distribution function
  - the angular distribution function
  - a cutoff-sensitivity check on the sp3 fraction

Usage:
    python scripts/analyze.py
    python scripts/analyze.py --dir results/final --cutoff 1.85
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

DENSITIES = [1.5, 2.0, 2.5, 3.0, 3.5]
CUTOFF = 1.85          # A, matches Deringer & Csanyi
RDF_RMAX = 6.0
RDF_BINS = 200
ADF_BINS = 180


# --------------------------------------------------------------- observables
def coordination(atoms, cutoff):
    """Number of neighbours within `cutoff` for every atom."""
    i = neighbor_list("i", atoms, cutoff)
    return np.bincount(i, minlength=len(atoms))


def rdf(atoms, rmax=RDF_RMAX, nbins=RDF_BINS):
    """Radial distribution function, normalised to bulk density."""
    d = neighbor_list("d", atoms, rmax)
    counts, edges = np.histogram(d, bins=nbins, range=(0, rmax))
    r = 0.5 * (edges[1:] + edges[:-1])
    dr = edges[1] - edges[0]
    number_density = len(atoms) / atoms.get_volume()
    shell_volume = 4 * np.pi * r ** 2 * dr
    return r, counts / (len(atoms) * number_density * shell_volume)


def adf(atoms, cutoff=CUTOFF, nbins=ADF_BINS):
    """Angular distribution over all bonded triplets."""
    i, _, D = neighbor_list("ijD", atoms, cutoff)
    angles = []
    for a in range(len(atoms)):
        v = D[i == a]
        if len(v) < 2:
            continue
        v = v / np.linalg.norm(v, axis=1)[:, None]
        for p in range(len(v)):
            for q in range(p + 1, len(v)):
                angles.append(np.degrees(np.arccos(np.clip(v[p] @ v[q], -1, 1))))
    angles = np.array(angles)
    hist, edges = np.histogram(angles, bins=nbins, range=(0, 180), density=True)
    return 0.5 * (edges[1:] + edges[:-1]), hist, angles


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/final")
    ap.add_argument("--cutoff", type=float, default=CUTOFF)
    args = ap.parse_args()

    stats = defaultdict(lambda: defaultdict(list))

    for rho in DENSITIES:
        files = sorted(glob.glob(os.path.join(args.dir, f"final_rho{rho}_r*.xyz")))
        if not files:
            print(f"no structures found for rho = {rho}")
            continue
        for path in files:
            atoms = read(path)
            n = len(atoms)
            c = coordination(atoms, args.cutoff)
            stats[rho]["sp"].append(100 * (c == 2).sum() / n)
            stats[rho]["sp2"].append(100 * (c == 3).sum() / n)
            stats[rho]["sp3"].append(100 * (c == 4).sum() / n)
            stats[rho]["coord"].append(c.mean())

            d = atoms.get_all_distances(mic=True)
            np.fill_diagonal(d, np.inf)
            stats[rho]["dmin"].append(d.min())

    # ---- coordination table ------------------------------------------------
    print(f"\nCoordination statistics  (cutoff {args.cutoff} A, mean +/- sd)")
    print(f"{'rho':>5} {'n':>2}  {'sp %':>13} {'sp2 %':>13} "
          f"{'sp3 %':>13} {'mean coord':>13}")
    print("-" * 68)
    for rho in DENSITIES:
        if rho not in stats:
            continue
        s = stats[rho]
        fmt = lambda k, p=1: (f"{np.mean(s[k]):.{p}f} +/- "
                              f"{np.std(s[k], ddof=1):.{p}f}")
        print(f"{rho:>5.1f} {len(s['sp3']):>2}  {fmt('sp'):>13} {fmt('sp2'):>13} "
              f"{fmt('sp3'):>13} {fmt('coord', 2):>13}")

    print("\nIndividual sp3 values per replica")
    for rho in DENSITIES:
        if rho in stats:
            print(f"  {rho}: " + ", ".join(f"{v:.1f}" for v in stats[rho]["sp3"]))

    # ---- RDF / ADF summary -------------------------------------------------
    print(f"\nRDF and ADF  (averaged over replicas)")
    print(f"{'rho':>5} {'1st peak':>9} {'min 1.7-2.0':>12} {'2nd peak':>9}   "
          f"{'ADF peak':>9} {'ADF mean':>9} {'>165 deg':>9}")
    print("-" * 72)
    for rho in DENSITIES:
        files = sorted(glob.glob(os.path.join(args.dir, f"final_rho{rho}_r*.xyz")))
        if not files:
            continue
        gs, hs, angs = [], [], []
        for path in files:
            atoms = read(path)
            r, g = rdf(atoms)
            gs.append(g)
            t, h, a = adf(atoms, args.cutoff)
            hs.append(h)
            angs.append(a)
        g = np.mean(gs, axis=0)
        h = np.mean(hs, axis=0)
        angs = np.concatenate(angs)

        first = (r > 1.0) & (r < 2.0)
        gap = (r > 1.7) & (r < 2.0)
        second = (r > 2.0) & (r < 3.2)
        p1 = r[first][np.argmax(g[first])]
        p2 = r[second][np.argmax(g[second])]
        print(f"{rho:>5.1f} {p1:>9.2f} {g[gap].min():>12.3f} {p2:>9.2f}   "
              f"{t[np.argmax(h)]:>9.1f} {angs.mean():>9.1f} "
              f"{100 * (angs > 165).sum() / len(angs):>8.1f}%")

    # ---- cutoff sensitivity ------------------------------------------------
    print("\nsp3 %% vs coordination cutoff  (robustness check)")
    cuts = [1.75, 1.80, 1.85, 1.90, 1.95]
    print(f"{'rho':>5}" + "".join(f"{c:>9.2f}" for c in cuts))
    print("-" * 50)
    for rho in DENSITIES:
        files = sorted(glob.glob(os.path.join(args.dir, f"final_rho{rho}_r*.xyz")))
        if not files:
            continue
        row = []
        for cut in cuts:
            vals = []
            for path in files:
                atoms = read(path)
                c = coordination(atoms, cut)
                vals.append(100 * (c == 4).sum() / len(atoms))
            row.append(np.mean(vals))
        print(f"{rho:>5.1f}" + "".join(f"{v:>9.1f}" for v in row))


if __name__ == "__main__":
    main()
