# Lab Notebook — Amorphous Carbon Melt–Quench with MACE-MP

**Goal:** reproduce the sp³-fraction-vs-density curve from Deringer & Csányi,
*Machine-learning based interatomic potential for amorphous carbon*,
Phys. Rev. B **95**, 094203 (2017) — using a foundation model instead of DFT.

**Status: complete.** 15 structures, 5 densities × 3 replicas, all finished.

---

## 1 · Final configuration

| | |
|---|---|
| Model | **MACE-MP, medium tier, MPA-0 checkpoint** (`medium-mpa-0`) |
| Precision | float32 (MACE's own recommendation for MD) |
| Neighbour list | ASE `primitive_neighbor_list` (matscipy replaced — see §5) |
| Cell | **343 atoms**, 7×7×7 simple-cubic start, periodic |
| Densities | 1.5, 2.0, 2.5, 3.0, 3.5 g/cm³ |
| Replicas | 3 per density (matches the paper's DFT sampling) |
| Thermostat | Langevin, friction 0.01 fs⁻¹, `fixcm=False` |
| Coordination cutoff | 1.85 Å (the paper's) |
| Hardware | RunPod, NVIDIA RTX 4090 |
| Software | mace-torch 0.3.16, ASE 3.29.0, torch 2.8.0+cu128 |

**Model naming:** MACE is the architecture (equivariant graph neural network).
MACE-MP is MACE trained on Materials Project data — a general-purpose foundation
model. **MPA-0** is a later training run than the original MP-0, adding a short-range
repulsive core for MD stability. `medium` is the size tier (L1, carries vector
features); `small` is L0, scalars only.

### Protocol

| Stage | Temperature | Steps | Timestep | Paper duration | **Actual simulated** |
|---|---|---|---|---|---|
| Randomize | 9000 K | 3000 | 0.25 fs | 3.0 ps | **0.75 ps** |
| Melt | 5000 K | 3000 | 0.25 fs | 3.0 ps | **0.75 ps** |
| Quench | 5000 → 300 K, exponential | 500 | 0.25 → 1 fs | 0.5 ps | **0.42 ps** |
| Anneal | 300 K | 3000 | 1 fs | 3.0 ps | 3.00 ps ✓ |
| **Total** | | **9,500** | | **9.5 ps** | **4.92 ps** |

Measurements taken from the final 300 K frame only.

> ⚠️ **Known defect — the hot stages ran a quarter of their intended duration.**
> The script sets `n_steps = int(ps * 1000)`, which assumes 1 fs per step. When the
> 0.25 fs hot timestep was introduced to fix the divergence at 9000 K, the step counts
> were not adjusted. **9,500 steps is correct; 9.5 ps is not.** Actual simulated time
> is 4.92 ps, with randomize and melt at 0.75 ps each instead of 3 ps.
>
> Two consequences:
> - **The melt was 4× shorter than the paper's.** That is the stage that erases the
>   starting lattice. The RDF shows no residual lattice order and the ADF lands on
>   109.5°, so it evidently melted — but that is inference, not equivalence.
> - **The quench rate is ~20 % faster than the paper's**: 4700 K over 0.42 ps
>   = 1.13 × 10¹⁶ K/s, against their 4700 K over 0.5 ps = 9.4 × 10¹⁵ K/s.
>   Quench rate directly affects sp³ content, so this is not cosmetic.
>
> **Correct step counts would be** 12,000 / 12,000 / 2,000 / 3,000 = **29,000 steps**,
> ≈ 105 min per structure at 215 ms/step.
>
> **Recommended verification:** rerun ρ = 3.0 at the corrected duration (~105 min,
> ~$1.30). If sp³ returns within the ±1.0 % replica error bar, the short melt
> demonstrably did not matter and that can be stated. If it shifts, the whole set
> needs rerunning (~26 h of pod time).

### Deviations from the paper — two deliberate, one defect

| | Paper | This work | Why |
|---|---|---|---|
| Cell | 216 atoms (6×6×6) | **343 atoms (7×7×7)** | Changed while testing a hypothesis that later proved wrong; kept because it costs little. The paper found 216- and 8000-atom cells gave practically identical RDFs and ADFs. |
| Timestep | 1 fs throughout | **0.25 fs above 2000 K** | The paper's 1 fs was tuned for DFT, which is far stiffer at short range than a foundation model. Required for stability at 9000 K. |
| Simulated time | 9.5 ps | **4.92 ps** ⚠️ | **Not deliberate — a defect.** Step counts were never rescaled when the hot timestep changed. See the warning below. |

Box edge at 343 atoms: 16.584, 15.067, 13.987, 13.162, 12.503 Å
for ρ = 1.5 → 3.5 g/cm³.

---

## 2 · Results

### Angular distribution function — the headline result

![ADF](results/figures/adf.png)

| ρ (g/cm³) | ADF peak | ADF mean | fraction > 165° |
|---|---|---|---|
| 1.5 | 124.5° | 121.7° | 4.2 % |
| 2.0 | 113.5° | 117.8° | 0.5 % |
| 2.5 | 114.5° | 114.4° | 0.1 % |
| 3.0 | 110.5° | 111.2° | 0.0 % |
| 3.5 | **109.5°** | 109.8° | 0.0 % |

**This is the strongest quantitative agreement in the study, and it is the result to
lead with.**

The paper states the ADF maxima sit "around 120° (109°)" at low (high) density — the
signatures of graphite-like sp² and diamond-like sp³ motifs. Measured here: **124.5° at
ρ = 1.5, falling monotonically to exactly 109.5° at ρ = 3.5** — the ideal tetrahedral
angle, hit on the nose.

Why this is the strongest claim available:

- It is a **stated numerical claim** in the paper's text, not a value read off a figure
  by eye. The sp³-vs-density comparison depends on digitising Fig. 10 for every density
  except 3.0; this does not.
- It is a **direct test of local bonding geometry** — the thing an interatomic potential
  either gets right or does not.
- **Nothing was fitted.** MACE-MP is a general-purpose foundation model trained on
  Materials Project data with no carbon-specific training whatsoever.
- The **180° tail also tracks the paper**: linear sp chains prominent at ρ = 1.5
  (4.2 % of angles above 165°), minor at 2.0, absent from 2.5 upward.

### Coordination statistics — mean ± sd over 3 replicas

| ρ (g/cm³) | sp (2-fold) | sp² (3-fold) | **sp³ (4-fold)** | mean coordination |
|---|---|---|---|---|
| 1.5 | 25.9 ± 1.2 % | 70.9 ± 1.2 % | **3.2 ± 1.1 %** | 2.77 ± 0.02 |
| 2.0 | 6.8 ± 1.5 % | 84.0 ± 1.0 % | **9.2 ± 1.6 %** | 3.02 ± 0.03 |
| 2.5 | 1.2 ± 0.5 % | 70.2 ± 1.2 % | **28.7 ± 1.7 %** | 3.28 ± 0.02 |
| 3.0 | 0.0 ± 0.0 % | 38.5 ± 1.0 % | **61.5 ± 1.0 %** | 3.62 ± 0.01 |
| 3.5 | 0.0 ± 0.0 % | 16.0 ± 2.0 % | **83.5 ± 1.2 %** | 3.84 ± 0.03 |

Individual sp³ values:

| ρ | r0 | r1 | r2 |
|---|---|---|---|
| 1.5 | 4.4 | 2.9 | 2.3 |
| 2.0 | 8.2 | 8.5 | 11.1 |
| 2.5 | 27.4 | 28.0 | 30.6 |
| 3.0 | 60.9 | 60.9 | 62.7 |
| 3.5 | 83.1 | 84.8 | 82.5 |

Essentially no atoms outside 2–4 coordination anywhere (one structure,
`rho3.5_r1`, has 5 five-fold atoms out of 343).

![sp3 vs density](results/figures/sp3_comparison.png)

### Radial distribution function

![RDF](results/figures/rdf.png)

| ρ | 1st peak (Å) | min g(r), 1.7–2.0 Å | 2nd peak (Å) |
|---|---|---|---|
| 1.5 | 1.42 | 0.000 | 2.56 |
| 2.0 | 1.46 | 0.000 | 2.50 |
| 2.5 | 1.42 | 0.000 | 2.47 |
| 3.0 | 1.48 | 0.009 | 2.47 |
| 3.5 | 1.52 | 0.000 | 2.38 |

**Passes the paper's amorphous-vs-liquid test.** The paper states that liquid
structures show a *nonzero* first RDF minimum near 1.9 Å, whereas amorphous
structures show a clean gap between first and second peaks. All five densities
show g(r) ≈ 0 across 1.7–2.0 Å. These are amorphous solids, not frozen liquids.

First-peak position shifts 1.42 → 1.52 Å with density, consistent with the
sp²→sp³ transition (sp³ C–C bonds are longer than sp²).

---

## 3 · Comparison with the paper

### The one value stated numerically in the paper

The paper gives **exactly one** sp³ number in its text: **≈70 % DFT at ρ = 3.0 g/cm³**
(Section IV C, describing Fig. 7). Everything else must be read off Fig. 10 by eye.

| | ρ = 3.0 sp³ |
|---|---|
| Paper, DFT-LDA | ≈ 70 % |
| Paper, their GAP | lower than DFT — "the sp³ count is still underestimated in the quenched amorphous phase" |
| **This work, MACE-MP (MPA-0), n=3** | **61.5 ± 1.0 %** |

**Within ~8.5 percentage points of the DFT reference**, with a different functional,
a different potential, and a foundation model used out of the box with no
carbon-specific fitting. The paper's own purpose-built GAP also undershoots DFT at
this density, and the paper notes ρ = 3.0 was the worst case for their model.

### Qualitative features — all reproduced

| Feature stated in the paper | Reproduced? |
|---|---|
| sp³ rises monotonically and steeply with density | ✅ 3.2 → 83.5 % |
| ADF peaks near 120° at low density, 109° at high | ✅ 124.5° → 109.5° |
| Amorphous RDFs show a gap between 1st and 2nd peaks | ✅ g(r) ≈ 0 at 1.7–2.0 Å for all |
| Linear sp chains prominent at low density only | ✅ 4.2 % of angles > 165° at 1.5, 0 % above 2.5 |
| ρ = 3.0 is "ta-C", the dense diamond-like form | ✅ 61.5 % sp³, mean coordination 3.62 |

### What cannot be claimed

- **Not a point-by-point match to Fig. 10.** Only the 3.0 g/cm³ value is printed in
  the text; the rest would have to be digitised from the figure by eye. Any
  comparison at other densities should be phrased as "against their figure," never
  "against published values."
- **Different exchange-correlation functional.** The paper's reference is DFT-LDA;
  MACE-MP is trained on PBE-based Materials Project data. A systematic offset is
  expected and is not evidence of model error.
- **n = 3, not 10.** The paper ran ten melt–quench cycles per density for their GAP
  and three for DFT. This work matches their DFT sampling, not their GAP sampling.

### Robustness: sp³ vs coordination cutoff

| ρ | 1.75 Å | 1.80 Å | **1.85 Å** | 1.90 Å | 1.95 Å |
|---|---|---|---|---|---|
| 1.5 | 3.0 | 3.0 | **3.2** | 3.4 | 3.6 |
| 2.0 | 7.7 | 8.8 | **9.2** | 10.2 | 11.0 |
| 2.5 | 27.5 | 28.7 | **28.7** | 28.9 | 28.9 |
| 3.0 | 58.7 | 60.2 | **61.5** | 62.1 | 62.9 |
| 3.5 | 82.5 | 83.3 | **83.5** | 83.7 | 83.1 |

Varying the cutoff by ±0.1 Å moves sp³ by at most ~2 percentage points. The result
is not a cutoff artifact.

---

## 4 · Timing

| | |
|---|---|
| ρ = 3.0, r0, start to finish in one process | **2046 s (34.1 min), 215 ms/step** |

⚠️ **The other rows of `run_log.csv` are not usable.** The script records wall clock
for the final invocation only, so any structure that was resumed after a crash
reports a fragment. ρ = 2.0 r0 shows 48.2 s / 5.1 ms per step, which is impossible.
**ρ = 3.0 r0 is the single clean timing figure.**

Earlier benchmarking (216 atoms, MP-0 `small`):

| Machine | Device | dtype | Model | ms/step |
|---|---|---|---|---|
| MacBook Pro M2 Pro | cpu | float64 | small | 2089 |
| Colab Tesla T4 | cuda | float64 | small | 1338 |
| Colab Tesla T4 | cuda | float32 | small | 270 |
| Colab Tesla T4 | cuda | float32 | small | 135 |

**float64 → float32 on a T4 gave a 5.0× speedup.** Turing-class GPUs run double
precision at roughly 1/32 of single-precision throughput. `nvidia-smi` showed
**GPU utilization at 0 %** throughout — 216 atoms is too small to occupy the card,
so the workload is latency-bound (CPU-side neighbour-list construction, host-device
transfer, Python loop overhead), not throughput-bound. A larger GPU would not help.

---

## 5 · The two-day failure and its root cause

Runs at ρ ≥ 3.0 stalled indefinitely — 2+ hours with no progress, on both Colab and
RunPod. The process stayed in state **R**, burned ~90 % CPU across ~4 threads, held
GPU memory with 0 % utilization, and **ignored SIGINT** (only `kill -9` worked).
No error, no traceback, no log entry.

### Six hypotheses, all wrong

1. Trajectory-writer I/O to FUSE-mounted Google Drive → rewrote to buffer locally, then removed the writer entirely. No change.
2. Colab session reclamation → reproduced on RunPod with a live terminal and verified process state.
3. Neighbour-list size scaling with density → pairs within the 6 Å cutoff scale smoothly (80, 80, 111, 146, 170 per atom); ρ=3.0 is only 1.8× the work of ρ=1.5.
4. OpenMP thread oversubscription → pinning all thread counts to 1 changed nothing.
5. Repeated `Langevin` object construction → the code created one per stage, not ~50; simplified to one per trajectory anyway.
6. Box edge below 2× the 6 Å cutoff → 343 atoms clears 12 Å at every density and still stalled.

### What actually found it

`faulthandler.dump_traceback_later()` firing during the stall, every time:

```
matscipy/neighbours.py:718        neighbour_list
mace/data/neighborhood.py:38      get_neighborhood
mace/data/atomic_data.py:178      from_config
mace/calculators/mace.py:536      _atoms_to_batch
mace/calculators/mace.py:603      calculate
ase/md/langevin.py:209            step
```

Pinned inside **matscipy's CPU neighbour-list construction**, during MACE's
preprocessing, *before the model ever ran*. That accounts for every symptom.

Swapping to ASE's `primitive_neighbor_list` did not fix the run but made the
underlying cause visible:

```
RuntimeWarning: invalid value encountered in cast
  bin_index_ic = np.floor(scaled_positions_ic * nbins_c).astype(int)
```

**The positions had become non-finite.** The trajectory was diverging numerically,
and matscipy was hanging on the resulting garbage instead of raising an error.

> **The stall was never an infrastructure problem. It was MACE-MP-0 blowing up at
> 9000 K and failing silently.**

### The fix — three changes

1. **`medium-mpa-0` instead of `small`.** The original MP-0 has no short-range
   repulsive core and is unstable far outside its training distribution; MPA-0 added
   one specifically for MD stability. ρ = 3.0 completed on the first attempt after
   MP-0 had failed at it repeatedly.
2. **0.25 fs timestep above 2000 K.** The paper's 1 fs was tuned for DFT.
3. **Divergence guards every 10 steps** — non-finite positions, max force > 200 eV/Å,
   minimum distance < 0.5 Å — so a blow-up raises immediately with stage and step
   number instead of hanging. Plus checkpointing and `--resume`, so a crash costs
   minutes rather than the whole run.

A 100-step guard was tried first and proved too coarse: the melt stage segfaulted
inside a block before the check fired.

### Residual instability

Even with all three fixes, runs still segfaulted intermittently — sometimes with
healthy physics right up to the crash (fmax ≈ 25 eV/Å, dmin ≈ 1.07 Å). Not diagnosed.
Worked around with an automatic retry-on-resume loop; each attempt banked 1000+ steps,
so structures completed after several restarts.

---

## 6 · Key results

- **Lead with the ADF.** Bond angles go 124.5° → 109.5° across the density range,
  landing exactly on the ideal tetrahedral angle at ρ = 3.5. It is a *stated* numerical
  claim in the paper — not a figure read by eye — it directly tests local bonding
  geometry, and nothing was fitted. The figure already exists (`adf.png`). This deserves
  its own space as the headline result, not a trailing clause.
- **61.5 ± 1.0 %** sp³ at ρ = 3.0 against the paper's ≈70 % DFT — a foundation model
  used out of the box, no carbon-specific training.
- The failure story is worth telling: a physics instability presented as an
  infrastructure problem for two days. Stack traces from inside the stall were what
  finally distinguished them; six plausible hypotheses were tested and eliminated first.
- **State the simulated time honestly: 4.92 ps, not 9.5 ps.** Randomize and melt ran
  0.75 ps each rather than 3 ps, and the quench rate is ~20 % faster than the paper's.
  This is the one number a computational person would check. Either fix it
  by rerunning, or say it plainly — do not let it be found.
- Precision is task-dependent, not a preference: float64 for geometry optimisation
  (the diamond check), float32 for MD. MACE's own guidance.
- Hardware was never the bottleneck. GPU utilization sat at 0 % — 216 atoms cannot
  occupy a T4. This is a latency-bound problem.

---

## 7 · Provenance

- Cells are seeded (`SEED = 0`) and reproducible.
- **The MD is not seeded** — Langevin forces and initial velocities are drawn
  independently. Replicas are genuinely independent trajectories, and no run is
  bit-reproducible.
- All 15 `final_*.xyz` files verified identical to their last checkpoints.
- ρ = 3.5 r0 is absent from `run_log.csv` because it was completed via
  `finish_anneal.py` after a segfault during the anneal; the structure is complete
  (dmin 1.289 Å, fully annealed).

### Superseded results (216 atoms, MP-0 `small`)

| ρ | sp³ then | sp³ now |
|---|---|---|
| 1.5 | 0.9 % and 5.1 % (two replicas) | 3.2 ± 1.1 % |
| 2.0 | 13.0 % | 9.2 ± 1.6 % |
| 2.5 | 24.5 % | 28.7 ± 1.7 % |

Kept only as a note on sampling: the two ρ=1.5 replicas differed by a factor of five
(0.9 % vs 5.1 %), which is why single structures cannot support absolute-agreement
claims. The current n=3 data has standard deviations of 1–2 %.
