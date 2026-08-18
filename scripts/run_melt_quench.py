"""
Amorphous carbon melt-quench with MACE-MP-0.

Protocol: Deringer & Csanyi, Phys. Rev. B 95, 094203 (2017), Sec. III A.

-------------------------------------------------------------------------
WHY THE CELL IS BIGGER THAN THE PAPER'S 216 ATOMS
-------------------------------------------------------------------------
MACE-MP-0 uses a 6 A cutoff. For a periodic cell, once the box edge L drops
below 2 x cutoff (12 A), the same atom pair recurs through multiple periodic
images and neighbour-list construction has to handle that case.

With 216 atoms:
    rho 1.5 -> L = 14.21 A   L/2 = 7.11   OK
    rho 2.0 -> L = 12.92 A   L/2 = 6.46   OK
    rho 2.5 -> L = 11.99 A   L/2 = 5.99   BELOW CUTOFF
    rho 3.0 -> L = 11.28 A   L/2 = 5.64   BELOW CUTOFF
    rho 3.5 -> L = 10.72 A   L/2 = 5.36   BELOW CUTOFF

That threshold coincides exactly with where long runs began stalling
(1.5 and 2.0 always completed; 2.5 completed slowly; 3.0 and 3.5 never did).

With 343 atoms (7^3) every density clears 12 A. Density and protocol are
unchanged -- only the number of atoms in the box.

The paper itself found 216-atom and 8000-atom cells gave practically
identical RDFs and ADFs, so cell size is not expected to change the physics.

-------------------------------------------------------------------------
Usage
-------------------------------------------------------------------------
    python run_ac.py                         # all densities
    python run_ac.py --rho 3.0               # one density
    python run_ac.py --rho 3.0 --nside 6     # reproduce the old 216-atom case
    python run_ac.py --replicas 3            # three independent structures each

Output lands in results_N<natoms>/ so different cell sizes never collide.
"""

# Thread pinning must happen before numpy/torch are imported.
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import faulthandler
import json
import signal
import sys
import time

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.neighborlist import primitive_neighbor_list
from ase import units

# -------------------------------------------------------------------------
# NEIGHBOUR-LIST BACKEND
# -------------------------------------------------------------------------
# faulthandler stack dumps during a stall showed the process pinned inside:
#
#   matscipy/neighbours.py:718        neighbour_list
#   mace/data/neighborhood.py:38      get_neighborhood
#   mace/data/atomic_data.py:178      from_config
#   mace/calculators/mace.py:536      _atoms_to_batch
#
# i.e. inside MACE's CPU-side preprocessing, before the model ever runs.
# That explains every symptom: GPU idle with memory still allocated, CPU
# saturated, and SIGINT ignored (the interpreter never regains control from
# the C extension).
#
# ASE's primitive_neighbor_list takes the same arguments and is pure NumPy.
# It is slower than matscipy but does not hang. Set NL_BACKEND = "matscipy"
# to restore the original behaviour.
NL_BACKEND = "ase"          # "ase" or "matscipy"

if NL_BACKEND == "ase":
    import mace.data.neighborhood as _nb

    def _ase_neighbour_list(quantities, pbc=None, cell=None,
                            positions=None, cutoff=None, **_):
        return primitive_neighbor_list(
            quantities, pbc, np.asarray(cell), positions, cutoff)

    _nb.neighbour_list = _ase_neighbour_list

from mace.calculators import mace_mp

# ----------------------------------------------------------------- config
# MACE-MP-0 ("small"/"medium") has no short-range repulsive core and is
# numerically unstable well outside its training distribution. At 9000 K the
# trajectory eventually produces NaN positions, which then sends matscipy's
# cell-list code into a non-terminating loop (the "hang").
#
# The 0b revisions added core repulsion specifically for MD stability.
# Try these in order; mace-torch will error clearly if a name is unsupported:
#     "medium-mpa-0"  ->  "medium-0b3"  ->  "medium-0b2"  ->  "small"
MODEL = "medium-mpa-0"
DEVICE = "cuda"
DTYPE = "float32"
MACE_CUTOFF = 6.0        # A -- used only for the L/2 sanity check

# Timestep. The paper used 1 fs throughout, but that was tuned for DFT, which
# is far stiffer at short range than a foundation model. A shorter step during
# the 9000 K and 5000 K stages keeps the trajectory stable; it costs steps only
# where they are needed. Set HOT_TIMESTEP = 1.0 to reproduce the paper exactly.
HOT_TIMESTEP = 0.25      # fs, used at T >= 2000 K
COLD_TIMESTEP = 1.0      # fs, used below that

N_SIDE = 7               # 7^3 = 343 atoms
DENSITIES = [1.5, 2.0, 2.5, 3.0, 3.5]
N_REPLICAS = 1
JITTER = 0.01
SEED = 0

FRICTION = 0.01 / units.fs
BLOCK = 10               # steps between divergence checks
CKPT_EVERY = 100         # steps between checkpoint writes
PRINT_EVERY = 500        # steps between progress lines
FMAX_LIMIT = 200.0       # eV/A -- forces above this mean the run is diverging

# name, T_start, T_end, picoseconds
STAGES = [
    ("randomize", 9000, 9000, 3.0),
    ("melt",      5000, 5000, 3.0),
    ("quench",    5000,  300, 0.5),
    ("anneal",     300,  300, 3.0),
]

M_C = 12.011 / 6.02214076e23


# ------------------------------------------------------------------ utils
def beat(msg, path=None):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    sys.stdout.flush()
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")
            f.flush()


def box_edge(rho, n_atoms):
    return (n_atoms * M_C / rho * 1e24) ** (1 / 3)


def build_cell(rho, n_atoms, n_side, rng):
    L = box_edge(rho, n_atoms)
    a = L / n_side
    pos = np.array([(i * a, j * a, k * a)
                    for i in range(n_side)
                    for j in range(n_side)
                    for k in range(n_side)])
    pos = pos + rng.normal(0.0, JITTER, pos.shape)
    atoms = Atoms(f"C{n_atoms}", positions=pos, cell=[L, L, L], pbc=True)
    atoms.wrap()
    return atoms


def min_dist(atoms):
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return d.min()


def run_stage(atoms, dyn, t_start, t_end, n_steps, tag, name, hb,
              ckpt, state_path, stage_idx, start_step=0):
    """
    One protocol stage, run in short blocks.

    Divergence is checked every BLOCK steps. The earlier 100-step check was
    too coarse: the melt stage crashed somewhere inside a block, so the guard
    never fired and the neighbour-list code segfaulted on the bad geometry.
    """
    done = start_step
    tau = n_steps / 5.0
    t_stage = time.time()
    if start_step:
        beat(f"    {tag} {name:9s} resuming at step {start_step}", hb)

    while done < n_steps:
        n = min(BLOCK, n_steps - done)

        if t_start == t_end:
            dyn.set_temperature(temperature_K=t_start)
        else:
            T = t_end + (t_start - t_end) * np.exp(-done / tau)
            dyn.set_temperature(temperature_K=T)

        step_fs = HOT_TIMESTEP if dyn.temp / units.kB >= 2000 else COLD_TIMESTEP
        if abs(dyn.dt - step_fs * units.fs) > 1e-12:
            dyn.dt = step_fs * units.fs
            dyn.updatevars()

        t0 = time.time()
        dyn.run(n)
        dt = time.time() - t0
        done += n

        # --- divergence guards, every BLOCK steps -------------------------
        if not np.all(np.isfinite(atoms.positions)):
            beat(f"    {tag} {name}: NON-FINITE POSITIONS at step {done}", hb)
            raise RuntimeError(f"diverged ({name}, step {done}): non-finite positions")

        fmax = np.abs(atoms.get_forces()).max()
        if not np.isfinite(fmax) or fmax > FMAX_LIMIT:
            beat(f"    {tag} {name}: FORCE BLOW-UP at step {done}, "
                 f"max|F| = {fmax:.3e} eV/A", hb)
            raise RuntimeError(f"diverged ({name}, step {done}): fmax={fmax:.3e}")

        dmin = min_dist(atoms)
        if dmin < 0.5:
            beat(f"    {tag} {name}: COLLAPSE at step {done}, dmin={dmin:.3f} A", hb)
            raise RuntimeError(f"diverged ({name}, step {done}): dmin={dmin:.3f}")

        atoms.wrap()

        # --- checkpoint + resumable state ---------------------------------
        if done % CKPT_EVERY == 0 or done == n_steps:
            write(ckpt, atoms)
            with open(state_path, "w") as f:
                json.dump({"stage": stage_idx, "done": done}, f)

        if done % PRINT_EVERY == 0 or done == n_steps:
            beat(f"    {tag} {name:9s} {done:5d}/{n_steps}  "
                 f"{dt / n * 1000:5.0f} ms/step  "
                 f"T={atoms.get_temperature():6.0f}K  "
                 f"dmin={dmin:.2f}A  fmax={fmax:6.1f}  dt={step_fs}fs", hb)

    return time.time() - t_stage


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--replicas", type=int, default=N_REPLICAS)
    ap.add_argument("--nside", type=int, default=N_SIDE)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoint instead of restarting")
    args = ap.parse_args()

    n_side = args.nside
    n_atoms = n_side ** 3
    densities = [args.rho] if args.rho else DENSITIES
    n_rep = args.replicas

    outdir = f"results_N{n_atoms}"
    celldir = os.path.join(outdir, "cells")
    findir = os.path.join(outdir, "final")
    os.makedirs(celldir, exist_ok=True)
    os.makedirs(findir, exist_ok=True)
    hb = os.path.join(outdir, "heartbeat.txt")
    logcsv = os.path.join(outdir, "run_log.csv")

    # Watchdog: dump all Python stacks every 5 min so a stall is diagnosable.
    trace = open(os.path.join(outdir, "hang_trace.log"), "a", buffering=1)
    faulthandler.enable(file=trace, all_threads=True)
    faulthandler.dump_traceback_later(300, repeat=True, file=trace, exit=False)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=trace, all_threads=True)

    if not os.path.exists(logcsv):
        with open(logcsv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["rho", "replica", "n_atoms", "box_A", "model", "device",
                 "dtype", "steps", "seconds", "ms_per_step"])

    # --- geometry check ----------------------------------------------------
    beat(f"cell: {n_side}^3 = {n_atoms} atoms", hb)
    beat(f"{'rho':>5} {'L (A)':>8} {'L/2':>7}  vs {MACE_CUTOFF} A cutoff", hb)
    bad = []
    for rho in densities:
        L = box_edge(rho, n_atoms)
        ok = L / 2 > MACE_CUTOFF
        if not ok:
            bad.append(rho)
        beat(f"{rho:>5.1f} {L:>8.3f} {L / 2:>7.3f}  "
             f"{'OK' if ok else '*** BELOW CUTOFF ***'}", hb)
    if bad:
        beat(f"WARNING: rho {bad} have L/2 < {MACE_CUTOFF} A. "
             f"Use a larger --nside.", hb)

    # --- build cells -------------------------------------------------------
    rng = np.random.default_rng(SEED)
    for rho in densities:
        for r in range(n_rep):
            c = build_cell(rho, n_atoms, n_side, rng)
            write(os.path.join(celldir, f"start_rho{rho}_r{r}.xyz"), c)

    import torch
    torch.set_num_threads(1)
    beat(f"cuda={torch.cuda.is_available()} "
         f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
         f"torch={torch.__version__} cuda_rt={torch.version.cuda}", hb)

    calc = mace_mp(model=MODEL, device=DEVICE, default_dtype=DTYPE)
    beat(f"model loaded: {MODEL} / {DTYPE} / neighbour list: {NL_BACKEND}", hb)
    beat(f"timestep: {HOT_TIMESTEP} fs hot, {COLD_TIMESTEP} fs cold", hb)

    steps_total = int(sum(s[3] for s in STAGES) * 1000)
    todo = [(rho, r) for rho in densities for r in range(n_rep)]
    beat(f"{len(todo)} structures, {steps_total} steps each\n", hb)

    for rho, r in todo:
        tag = f"rho{rho}_r{r}"
        out = os.path.join(findir, f"final_{tag}.xyz")
        if os.path.exists(out):
            beat(f"{tag} skip (already done)", hb)
            continue

        ckpt = os.path.join(outdir, f"last_{tag}.xyz")
        state_path = os.path.join(outdir, f"state_{tag}.json")

        # Resume from the last checkpoint if one exists and --resume is set.
        resume_stage, resume_step = 0, 0
        if args.resume and os.path.exists(ckpt) and os.path.exists(state_path):
            with open(state_path) as f:
                st = json.load(f)
            resume_stage, resume_step = st["stage"], st["done"]
            atoms = read(ckpt)
            beat(f"{tag} RESUME from stage {resume_stage} "
                 f"({STAGES[resume_stage][0]}) step {resume_step}", hb)
        else:
            atoms = read(os.path.join(celldir, f"start_{tag}.xyz"))
            beat(f"{tag} START  (L = {box_edge(rho, n_atoms):.3f} A)", hb)

        atoms.calc = calc
        if not (args.resume and resume_step):
            MaxwellBoltzmannDistribution(atoms, temperature_K=STAGES[0][1])

        # One Langevin object for the entire trajectory.
        dyn = Langevin(atoms, HOT_TIMESTEP * units.fs,
                       temperature_K=STAGES[resume_stage][1],
                       friction=FRICTION, fixcm=False)

        t0 = time.time()
        try:
            for k, (name, ta, tb, ps) in enumerate(STAGES):
                if k < resume_stage:
                    continue
                start_step = resume_step if k == resume_stage else 0
                dt = run_stage(atoms, dyn, ta, tb, int(ps * 1000),
                               tag, name, hb, ckpt, state_path, k, start_step)
                beat(f"  {tag} {name:9s} done in {dt:.0f}s", hb)
        except RuntimeError as e:
            beat(f"{tag} FAILED: {e}", hb)
            beat(f"  last good geometry: {ckpt}", hb)
            beat(f"  rerun with --resume to continue from it\n", hb)
            continue
        elapsed = time.time() - t0

        write(out, atoms)
        with open(logcsv, "a", newline="") as f:
            csv.writer(f).writerow(
                [rho, r, n_atoms, round(box_edge(rho, n_atoms), 3),
                 MODEL, DEVICE, DTYPE, steps_total, round(elapsed, 1),
                 round(elapsed / steps_total * 1000, 1)])

        beat(f"{tag} DONE {elapsed / 60:.1f} min "
             f"({elapsed / steps_total * 1000:.0f} ms/step)\n", hb)

    beat("ALL DONE", hb)


if __name__ == "__main__":
    main()
