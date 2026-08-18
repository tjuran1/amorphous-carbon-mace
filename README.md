# Amorphous carbon with a foundation model

Reproducing the sp³-fraction-versus-density curve of
**Deringer & Csányi, *Machine-learning based interatomic potential for amorphous carbon*,
Phys. Rev. B 95, 094203 (2017)** — using **MACE-MP**, a general-purpose foundation model,
in place of the DFT and the carbon-specific GAP potential used in the original work.

The question: how far does a foundation model trained on Materials Project data, with no
carbon-specific fitting, get on a problem a purpose-built potential was designed for?

---

## Result

![sp3 vs density](results/figures/sp3_comparison.png)

**MACE-MP tracks the paper's carbon-specific GAP to within ~4 percentage points at every
density**, and both sit below the DFT reference by a similar margin — a deviation the
paper itself notes for the quenched amorphous phase.

| ρ (g/cm³) | sp (2-fold) | sp² (3-fold) | **sp³ (4-fold)** | mean coordination |
|---|---|---|---|---|
| 1.5 | 25.9 ± 1.2 % | 70.9 ± 1.2 % | **3.2 ± 1.1 %** | 2.77 ± 0.02 |
| 2.0 | 6.8 ± 1.5 % | 84.0 ± 1.0 % | **9.2 ± 1.6 %** | 3.02 ± 0.03 |
| 2.5 | 1.2 ± 0.5 % | 70.2 ± 1.2 % | **28.7 ± 1.7 %** | 3.28 ± 0.02 |
| 3.0 | 0.0 ± 0.0 % | 38.5 ± 1.0 % | **61.5 ± 1.0 %** | 3.62 ± 0.01 |
| 3.5 | 0.0 ± 0.0 % | 16.0 ± 2.0 % | **83.5 ± 1.2 %** | 3.84 ± 0.03 |

Mean ± standard deviation over three independent melt–quench trajectories per density,
1.85 Å coordination cutoff (the paper's).

### Bond angles land on the tetrahedral value

![ADF](results/figures/adf.png)

The paper states the angular distribution maxima sit "around 120° (109°)" at low (high)
density — the signatures of graphite-like sp² and diamond-like sp³ bonding.

| ρ (g/cm³) | ADF peak | fraction of angles > 165° |
|---|---|---|
| 1.5 | 124.5° | 4.2 % |
| 2.0 | 113.5° | 0.5 % |
| 2.5 | 114.5° | 0.1 % |
| 3.0 | 110.5° | 0.0 % |
| 3.5 | **109.5°** | 0.0 % |

109.5° is the ideal tetrahedral angle. This is a stated numerical claim in the paper's
text rather than a value read off a figure, which makes it the cleanest test in the study
— and nothing was fitted to carbon to get it. The 180° tail tracks the paper too: linear
sp chains prominent at ρ = 1.5, minor at 2.0, gone by 2.5.

### These are amorphous solids, not frozen liquids

![RDF](results/figures/rdf.png)

The paper's own test: liquid structures show a nonzero first RDF minimum near 1.9 Å,
whereas amorphous structures show a clean gap between the first and second peaks.
All five densities show g(r) ≈ 0 across 1.7–2.0 Å. The first peak shifts 1.42 → 1.52 Å
with density, consistent with the sp² → sp³ transition.

---

## Method

| | |
|---|---|
| Model | MACE-MP, medium tier, MPA-0 checkpoint (`medium-mpa-0`) |
| Precision | float32 for MD, float64 for geometry optimisation |
| Cell | 343 atoms (7×7×7), simple-cubic start, periodic |
| Densities | 1.5, 2.0, 2.5, 3.0, 3.5 g/cm³ × 3 replicas |
| Thermostat | Langevin, friction 0.01 fs⁻¹ |
| Hardware | NVIDIA RTX 4090 (rented), ~34 min per structure |

Protocol, following Sec. III A of the paper: randomize at 9000 K → hold liquid at 5000 K
→ exponential quench to 300 K → anneal at 300 K. Measurements from the final 300 K frame.

### Deviations from the paper

| | Paper | This work | Why |
|---|---|---|---|
| Cell | 216 atoms | 343 atoms | The paper found 216- and 8000-atom cells gave practically identical RDFs and ADFs, so this should not affect the structure. |
| Timestep | 1 fs throughout | 0.25 fs above 2000 K | The paper's 1 fs was tuned for DFT, which is far stiffer at short range than a foundation model. Required for stability at 9000 K — see the note on model choice below. |
| Simulated time | 9.5 ps | **4.92 ps** | Step counts were not rescaled when the shorter hot timestep was introduced. The hot stages ran 0.75 ps each instead of 3 ps, and the quench rate is ~20 % faster than the paper's. Documented rather than hidden; see `NOTES.md`. |

### On model choice

The original MACE-MP-0 checkpoint has no short-range repulsive core and is numerically
unstable well outside its training distribution. At 9000 K it eventually produced
non-finite positions, which then sent the neighbour-list code into a non-terminating loop
— a silent hang with no error. The MPA-0 checkpoint added core repulsion specifically for
MD stability and completed every density. `NOTES.md` documents the diagnosis.

---

## Reproducing

```bash
pip install -r requirements.txt

# run the melt-quench (needs a CUDA GPU; ~34 min per structure)
python scripts/run_melt_quench.py --replicas 3

# analyse the structures already in this repo
python scripts/analyze.py

# regenerate the figures
python scripts/plot_figures.py
```

`run_melt_quench.py` is resumable: each structure checkpoints every 100 steps, and
`--resume` continues from the last good geometry. It also carries divergence guards
(non-finite positions, max force, minimum interatomic distance) that fail loudly with a
stage and step number instead of hanging.

```
scripts/
  run_melt_quench.py   builds cells, runs MD, writes structures
  analyze.py           coordination, RDF, ADF, cutoff sensitivity
  plot_figures.py      the three figures above
results/
  final/               15 relaxed structures (extended XYZ)
  figures/             generated figures
  run_log.csv          wall clock per structure
NOTES.md               lab notebook: full protocol, diagnosis, caveats
```

---

## Limitations

- **n = 3 per density.** The paper ran ten melt–quench cycles per density for GAP and
  three for DFT. This matches their DFT sampling, not their GAP sampling.
- **Different exchange-correlation functional.** The paper's reference is DFT-LDA;
  MACE-MP is trained on PBE-based Materials Project data. A systematic offset is expected.
- **Reference values other than ρ = 3.0 were read off Figure 10 by eye.** Only the
  ≈70 % DFT value at ρ = 3.0 is printed in the paper's text. Comparisons at other
  densities should be phrased as "against their figure," never "against published values."
- **Simulated time is 4.92 ps, not the paper's 9.5 ps** (see above). Quench rate affects
  sp³ content, so this is a real difference and not cosmetic.

## Reference

V. L. Deringer and G. Csányi, *Machine-learning based interatomic potential for amorphous
carbon*, Phys. Rev. B **95**, 094203 (2017). [arXiv:1611.03277](https://arxiv.org/abs/1611.03277)

Model: [MACE-MP](https://github.com/ACEsuit/mace-mp) · [mace-torch](https://github.com/ACEsuit/mace)
