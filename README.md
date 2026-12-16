# Consensus-Gated Lateral Prompting (`CG-Lateral`)

Official code, standalone agent skill (`CG-Lateral-SKILL.md`, v2.7 on `main`; exact paper snapshot `v2.6` at tag [`v1.0`](https://github.com/mfischetti-arch/cg-lateral/releases/tag/v1.0)), verified open-weight benchmark archives, deterministic paper-asset pipeline, and curated 28-instance Zenodo catalog for:

> **Matteo Fischetti**, *Consensus-Gated Lateral Prompting for Mathematical Discovery* (December 2026).  
> **arXiv:** [`arXiv:2612.17067`](https://arxiv.org/abs/2612.17067) (`cs.AI`, cross-listed `cs.LG`, `math.OC`) · **Zenodo Archive:** [`10.5281/zenodo.25061496`](https://doi.org/10.5281/zenodo.25061496) · **Preprint PDF:** [`Lateral-Prompting-Paper-2026-12-10.pdf`](Lateral-Prompting-Paper-2026-12-10.pdf)

## Repository Layout

- [`CG-Lateral-SKILL.md`](CG-Lateral-SKILL.md) — Standalone agent skill specification (`v2.7` on `main`, adding mandatory verbatim `PO` and descendant provenance logging in `§1.1`/`§6.2`; the exact `v2.6` paper snapshot is preserved at tag `v1.0`).
- [`paper/`](paper/) — LaTeX manuscript (`manuscript.tex`), verified 50-entry bibliography (`verified_bibliography.tex`), deterministic asset generator (`build_paper_assets.py`), auto-generated LaTeX tables (`paper/tables/`), and vector figures (`paper/figures/`).
- [`cluster_upscale/`](cluster_upscale/) — Open-weight benchmark harness (`lateral_arms.py`, `ams_vllm_adapter.py`, `graders.py`, `vllm_client.py`, `run_upscale_bench.py`, `confirm_prospective_n60.jsonl`, unit tests).
- [`docs/`](docs/) — Pre-specified internal Block 2 protocol (`PREREGISTRATION_TRIAL123_2026-12-06.md`, SHA-256 prefix `0e6a5a4453ce`) and bibliography mirror.
- [`runs/`](runs/) & [`benchmark/gold_locked.json`](benchmark/gold_locked.json) — SHA-256 verified raw archives for all open-weight Block 1 (`N = 280` evaluations/method), Block 2 (`2,560` tabulated matched-cap evaluations across `Qwen3.5-9B` and `Qwen3-32B-FP8`), and bounded `ArXivMath` diagnostic runs.

## Deterministic Reproduction

All open-weight tables, figures, statistical tests (exact two-sided McNemar, problem-clustered sign-flip permutations, Holm–Bonferroni corrections), and inline numerical macros regenerate deterministically from the archived raw files:

```bash
python paper/build_paper_assets.py
cd paper && pdflatex -interaction=nonstopmode manuscript.tex && pdflatex -interaction=nonstopmode manuscript.tex
```

### Verified Raw Inputs (SHA-256 12-char Prefixes)

| File | SHA-256 Prefix |
|---|---|
| `runs/upscale_qwen35_9b_all140.zip` | `95654afee61b` |
| `runs/upscale_suite2_all280.zip` | `977d36a30c98` |
| `runs/upscale_trial123_qwen35_9b_2260.zip` | `7889a6157887` |
| `runs/upscale_trial3b_q32b_prospective60_300.zip` | `469b9cd63f1b` |
| `cluster_upscale/confirm_prospective_n60.jsonl` | `ac173136182b` |
| `runs/claude_haiku55_v21_full23.zip` | `6003f003a3c4` |
| `runs/claude_sonnet55_v21_full23.zip` | `a4ac5088af91` |
| `runs/gpt61_cg_lateral_full23/results.jsonl` | `f09c2d86c297` |
| `benchmark/gold_locked.json` | `c64aa38ea17d` |
| `docs/PREREGISTRATION_TRIAL123_2026-12-06.md` | `0e6a5a4453ce` |

## Curated 28-Instance Open-Problem Zenodo Portfolio

All 28 records carry Lean 4 kernel checks (27 zero-dependency Pure Lean 4.36.0 + 1 Mathlib/`native_decide` archive on Record 15; `7 Full pure + 1 Full Mathlib`, `18 Core`, `2 Axiom` with external Python RUP checkers on Records 14 & 24).

| # | Domain | Problem Instance | Library | Status | Active Wall | Audits (Models) | PO | Scope | Thms | Zenodo DOI |
|---:|---|---|---|---|---:|---|---|---|---|---|
| 1 | Covering & Hadwiger Geom. | Optimal covering of the unit square by 8 equal disks | Covering lit. | Closed | 3.8 h | 4 (G,A,O) | Yes* | Core | 94 | [10.5281/zenodo.24991409](https://doi.org/10.5281/zenodo.24991409) |
| 2 | Covering & Hadwiger Geom. | Optimal covering of the unit square by 9 equal disks | Covering lit. | Closed | 3.0 h | 4 (G,A,O) | Yes* | Core | 100 | [10.5281/zenodo.24992239](https://doi.org/10.5281/zenodo.24992239) |
| 3 | Covering & Hadwiger Geom. | Optimal covering of the unit square by 10 disks (30+ yr open) | Covering lit. | Closed | 3.9 h | 4 (G,A,O) | No | Core | 134 | [10.5281/zenodo.24997291](https://doi.org/10.5281/zenodo.24997291) |
| 4 | Covering & Hadwiger Geom. | Optimal covering of equilateral triangle by 7 equal disks | Covering lit. | Closed | 5.3 h | 5 (G,A,O) | Yes* | Core | 172 | [10.5281/zenodo.24992131](https://doi.org/10.5281/zenodo.24992131) |
| 5 | Covering & Hadwiger Geom. | Optimal covering of equilateral triangle by 8 equal disks | Covering lit. | Closed | 3.9 h | 4 (G,A,O) | Yes* | Core | 118 | [10.5281/zenodo.24991495](https://doi.org/10.5281/zenodo.24991495) |
| 6 | Covering & Hadwiger Geom. | Optimal covering of regular pentagon by 6 equal disks | Covering lit. | Closed | 2.4 h | 5 (G,A,O) | No | Core | 113 | [10.5281/zenodo.24995645](https://doi.org/10.5281/zenodo.24995645) |
| 7 | Covering & Hadwiger Geom. | Optimal covering of regular pentagon by 7 equal disks (0-split) | Covering lit. | Closed | 2.6 h | 4 (G,A,O) | No | Core | 95 | [10.5281/zenodo.24997967](https://doi.org/10.5281/zenodo.24997967) |
| 8 | Covering & Hadwiger Geom. | Optimal covering of regular hexagon by 8 equal disks (0-split) | Covering lit. | Closed | 2.6 h | 5 (G,A,O) | No | Core | 91 | [10.5281/zenodo.24996322](https://doi.org/10.5281/zenodo.24996322) |
| 9 | Covering & Hadwiger Geom. | Optimal covering of regular hexagon by 9 equal disks (0-split) | Covering lit. | Closed | 2.3 h | 4 (G,A,O) | No | Core | 92 | [10.5281/zenodo.24997086](https://doi.org/10.5281/zenodo.24997086) |
| 10 | Covering & Hadwiger Geom. | Hadwiger simplices Gamma_{n+3}(S^n) (n>= 3) & Gamma_7(S^3)=7/11 | Covering lit. | Closed | 2.3 h | 3 (G,A,O) | No | Core | 216 | [10.5281/zenodo.25008484](https://doi.org/10.5281/zenodo.25008484) |
| 11 | Discrete & Convex Geometry | Packing n=6 unit regular hexagons (#6.35) | AlphaEvolve | Closed | 1.7 h | 2 (G,A,O) | Yes* | Core | 75 | [10.5281/zenodo.24987716](https://doi.org/10.5281/zenodo.24987716) |
| 12 | Discrete & Convex Geometry | Packing n=7 unit regular hexagons (#6.35, v2) | AlphaEvolve | Closed | 3.7 h | 5 (G,A,O) | Yes* | Core | 76 | [10.5281/zenodo.24986200](https://doi.org/10.5281/zenodo.24986200) |
| 13 | Analysis & Poly. Ineq. | Primal Smale mean value conjecture at d=6 (Q-SOS) | AlphaEvolve | Closed | 1.6 h | 2 (G,A,O) | Yes* | Core | 253 | [10.5281/zenodo.24988335](https://doi.org/10.5281/zenodo.24988335) |
| 14 | Polyhedral & Comb. Opt. | Hirsch bound Delta(4,13)<= 9 (4-polytopes & 3-spheres) | Classical | Subcase | 4.4 h | 10 (A,O) | No | Axiom | 110† | [10.5281/zenodo.24917813](https://doi.org/10.5281/zenodo.24917813) |
| 15 | Extremal Combinatorics | Frankl union-closed conjecture at height 5 (v2) | Classical | Subcase | 15.7 h | 3 (A,O) | Yes* | Full | 108* | [10.5281/zenodo.24956450](https://doi.org/10.5281/zenodo.24956450) |
| 16 | Math. Physics & Biology | Static vacuum Einstein Lambda > 0 (cubic horizon-flux bound) | Classical | Subcase | 6.7 h | 9 (A,O) | No | Core | 40 | [10.5281/zenodo.24922006](https://doi.org/10.5281/zenodo.24922006) |
| 17 | Extremal Combinatorics | Tuza's conjecture (Delta(T(G))<= 5, link-block <= 13 / cycles, v2) | Classical | Subcase | 10.6 h | 10 (G,A,O) | No | Full | 64 | [10.5281/zenodo.24974344](https://doi.org/10.5281/zenodo.24974344) |
| 18 | Extremal Combinatorics | Tutte's 3-flow conjecture (5-edge-cut shores <= 11) | Classical | Subcase | 6.3 h | 9 (A,O) | No | Full | 95 | [10.5281/zenodo.24928913](https://doi.org/10.5281/zenodo.24928913) |
| 19 | Polyhedral & Comb. Opt. | Seymour's dyadic conjecture (|S∩ B|<= 5) | Classical | Subcase | 3.7 h | 7 (A,O) | No | Full | 50 | [10.5281/zenodo.24932330](https://doi.org/10.5281/zenodo.24932330) |
| 20 | Math. Physics & Biology | Conformally hyperbolic AdS Penrose (C^1 trace threshold) | Classical | Subcase | 4.4 h | 10 (A,O) | No | Core | 39 | [10.5281/zenodo.24945423](https://doi.org/10.5281/zenodo.24945423) |
| 21 | Polyhedral & Comb. Opt. | Seymour's dyadic conjecture (|S∩ B|<= 7, rank <= 7) | Classical | Subcase | 2.1 h | 5 (A,O) | No | Full | 85 | [10.5281/zenodo.24956990](https://doi.org/10.5281/zenodo.24956990) |
| 22 | Extremal Combinatorics | Frankl conjecture (3-set T with h(D_T)<= 3, unbounded h^*) | Classical | Subcase | 3.2 h | 6 (G,A,O) | No | Full | 58 | [10.5281/zenodo.24961207](https://doi.org/10.5281/zenodo.24961207) |
| 23 | Polyhedral & Comb. Opt. | Conforti--Cornu'ejols (rank <= 3, tau<= 2, star-MFMC, 2-sum) | Classical | Subcase | 5.9 h | 6 (G,A,O) | No | Full | 92 | [10.5281/zenodo.24968574](https://doi.org/10.5281/zenodo.24968574) |
| 24 | Polyhedral & Comb. Opt. | Hirsch bound Delta(4,14)<= 10 (4-polytopes & 3-spheres) | Classical | Subcase | 3.6 h | 6 (G,A,O) | No | Axiom | 171† | [10.5281/zenodo.24970388](https://doi.org/10.5281/zenodo.24970388) |
| 25 | Math. Physics & Biology | Dual-site phosphorylation unbounded multistability | Classical | Subcase | 7.1 h | 8 (G,A,O) | No | Core | 74 | [10.5281/zenodo.24972589](https://doi.org/10.5281/zenodo.24972589) |
| 26 | Extremal Combinatorics | Earth--Moon biplanar graphs (i_3(G)<= 1 => chi(G)<= 9) | FrontierMath | Subcase | 3.8 h | 10 (G,A,O) | No | Full | 103 | [10.5281/zenodo.24973798](https://doi.org/10.5281/zenodo.24973798) |
| 27 | Discrete & Convex Geometry | Szemer'edi--Trotter incidence lower-bound constant (#6.56, v2) | AlphaEvolve | Subcase | 4.8 h | 7 (G,A,O) | Yes* | Core | 80 | [10.5281/zenodo.24985483](https://doi.org/10.5281/zenodo.24985483) |
| 28 | Analysis & Poly. Ineq. | Rudin polynomials on S^d (low-degree bounds, v2) | AlphaEvolve | Subcase | 5.9 h | 8 (G,A,O) | Yes* | Core | 129 | [10.5281/zenodo.24985988](https://doi.org/10.5281/zenodo.24985988) |

### Excluded Exploratory Preprints (Selection Transparency, 10 Records)

| # | Problem / Preprint Topic | Library | Zenodo DOI | Exclusion Reason |
|---:|---|---|---|---|
| 1 | CRNT global attractor (n=4, 3+3 linkage, 29,700 nets) | Classical | [10.5281/zenodo.24946424](https://doi.org/10.5281/zenodo.24946424) | Prior-art overlap (weakly reversible persistence) |
| 2 | CRNT global attractor (n=4, 4+2 linkage, 43,770 nets) | Classical | [10.5281/zenodo.24953394](https://doi.org/10.5281/zenodo.24953394) | Prior-art overlap (weakly reversible persistence) |
| 3 | CRNT global attractor (n=4, (3,2,2) linkage, 425,355 nets) | Classical | [10.5281/zenodo.24960912](https://doi.org/10.5281/zenodo.24960912) | Prior-art overlap (weakly reversible persistence) |
| 4 | Metric TSP 4/3 gap (half-integral <= n+10 edges, v3) | Classical | [10.5281/zenodo.24971816](https://doi.org/10.5281/zenodo.24971816) | Prior-art overlap with adjacent public preprint |
| 5 | Benguria--Loss ovals projection-averaging constant | AlphaEvolve | [10.5281/zenodo.24985240](https://doi.org/10.5281/zenodo.24985240) | Prior-art overlap (November 2026 preprint) |
| 6 | Erdos problem #324 (polynomial Sidon, limited regime) | FrontierMath | [10.5281/zenodo.24985373](https://doi.org/10.5281/zenodo.24985373) | Limited-scope note (partial regime only) |
| 7 | Sphere volume C(10) upper-bound certification (v2) | AlphaEvolve | [10.5281/zenodo.24986316](https://doi.org/10.5281/zenodo.24986316) | Independent re-proof of known bound; no Lean 4 |
| 8 | 3D moving sofa conditional upper-bound proof (v2) | AlphaEvolve | [10.5281/zenodo.24986450](https://doi.org/10.5281/zenodo.24986450) | Conditional / superseded bound; no Lean 4 |
| 9 | Primal Smale mean value conjecture at d=5 (Q-SOS) | AlphaEvolve | [10.5281/zenodo.24987885](https://doi.org/10.5281/zenodo.24987885) | Independent re-proof of settled d=5 case |
| 10 | Optimal covering of the unit square by 6 equal disks | Covering lit. | [10.5281/zenodo.24989362](https://doi.org/10.5281/zenodo.24989362) | Independent re-proof of settled case (2019) |

## Citation

```bibtex
@misc{fischetti2026cglateral,
  author        = {Matteo Fischetti},
  title         = {Consensus-Gated Lateral Prompting for Mathematical Discovery},
  year          = {2026},
  eprint        = {2612.17067},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.17067},
  doi           = {10.5281/zenodo.25061496}
}
```

## Licensing

- **Code, scripts, and `CG-Lateral-SKILL.md`:** MIT License (see [`LICENSE`](LICENSE)).
- **Manuscript (`paper/manuscript.tex`, `Lateral-Prompting-Paper-2026-12-10.pdf`):** Author-retained copyright under the standard arXiv non-exclusive license to distribute (non-CC).
