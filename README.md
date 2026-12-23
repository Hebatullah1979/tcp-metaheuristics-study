# Do Metaphor-Based Metaheuristics Improve Test Case Prioritization?

Replication package for the paper *"Do Metaphor-Based Metaheuristics Improve Test Case
Prioritization? An Empirical Study on Real Faults and Continuous-Integration Builds"* by
Hebatullah Khattab and Amer Abu Salem, Computer Science Department, Zarqa University, Jordan.

The study compares four metaphor-based algorithms (GWO, WOA, HHO, AO) with three classical
metaheuristics (GA, PSO, DE), random search and simple non-search prioritizers. All search
algorithms in a comparison get the same number of fitness evaluations.

| Study | Data | Search objective | Evaluated with |
|---|---|---|---|
| Coverage-based | 346 real faults from 5 Defects4J projects | Method coverage (APMC) | APFD |
| History-based | 376 failing CI builds from 20 RTPTorrent projects | APFDc on earlier failing builds | APFDc on the next failing build |

## Main findings

- **Coverage score and fault detection come apart.** On Defects4J the algorithms reach very
  different APMC, yet the APFD of each is practically equivalent to that of a random shuffle
  (all 95% confidence intervals within ±0.05).
- **Additional greedy does better, mostly on one project.** It beats every search algorithm by
  0.06 to 0.07 APFD. Almost all of this advantage comes from Closure.
- **A larger budget does not help.** Five times as many evaluations raise APMC, but no change in
  APFD is significant.
- **A simple rule is enough on CI builds.** No search algorithm is significantly better than
  running the most recently failed tests first.

## Contents

```
code/
  tcp/                    library
    core.py               data loading, lossless coverage compaction, APMC, APFD
    baselines.py          Random, total greedy, additional greedy
    metaheuristics.py     random search, GA, PSO, DE, GWO, WOA, HHO, AO
    ci.py                 history-based CI study, APFDc
    kendall_util.py       similarity of orderings
  preprocess_*.py, map_rtp_builds.py    raw data -> data/processed
  run_*.py                experiments
  analyze*.py, posthoc_closure.py       results -> tables and figures
  sanity_check.py         checks of the compaction and the metrics
data/processed/
  d4jm/                   coverage matrix and failing tests, one .npz file per fault
  rtp/                    test results per job, one .csv.gz file per project
results/                  raw results (zipped) and analysis summaries
```

Each script describes its design and arguments in the comment at its top. These files are kept
for transparency but are not needed to reproduce the paper: `pilot.py`, `review_checks.py`,
`tiebreak_check.py`, `inspect_h5.py` and `peek_rtp.py`.

## Requirements

Python 3.12 with NumPy, SciPy, pandas, Matplotlib and h5py. The study used Python 3.12.10 and:

```
pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.1 matplotlib==3.11.2 h5py==3.16.0
```

Everything was run on Windows 11 and has not been tested on Linux or macOS.
Run all commands below from the root of the repository.

## Quick check (seconds)

```
python -I code/sanity_check.py code data/processed/d4jm
python -I code/run_rerun.py code data/processed/d4jm runs/tiny_d4j --tiny
python -I code/run_ci_experiment.py code data/processed/rtp runs/tiny_ci --tiny
```

## Reproduce the tables from the published results (a few minutes)

**1. Unpack the raw results** (PowerShell):

```powershell
Expand-Archive results/full/raw_results.zip runs/full
Expand-Archive results/rerun/parts.zip runs/rerun
Expand-Archive results/ci_v2/parts.zip runs/ci
Expand-Archive results/tiebreak/parts.zip runs/tiebreak/parts
Expand-Archive results/budget/parts.zip runs/budget/parts
foreach ($d in 'full','rerun','tiebreak','budget') { Copy-Item results/$d/design.json runs/$d/ }
```

**2. Run the analyses in this order:**

```
python -I code/analyze.py runs/full out
python -I code/analyze_rerun.py runs/rerun out runs/full
python -I code/analyze_tiebreak.py runs/tiebreak runs/rerun out runs/tiebreak/analysis_tiebreak.md
python -I code/analyze_budget.py runs/budget runs/rerun runs/full out runs/budget/analysis_budget.md
python -I code/posthoc_closure.py runs/rerun runs/full runs/rerun/posthoc_closure.md
python -I code/analyze_ci.py runs/ci out
```

LaTeX tables go to `out/tables`, figures to `out/figures`, and text summaries to the folders in
`runs`. The order matters: `analyze_rerun.py` also writes a `tiebreak_effect.tex` from an older,
uncontrolled comparison, and `analyze_tiebreak.py` replaces it with the one in the paper.

| In the paper | Script | Files |
|---|---|---|
| Defects4J: APFD, APMC, run time, convergence | `analyze_rerun.py` | `apfd_*`, `apmc_*`, `time`, `convergence` |
| Similarity of orderings | `analyze_rerun.py` | `kendall` (see the note below) |
| Closure compared with the other projects | `posthoc_closure.py` | `posthoc_closure.md` |
| Tie-breaking | `analyze_tiebreak.py` | `tiebreak_effect` |
| Larger budget | `analyze_budget.py` | `budget_change`, `budget_closure` |
| Search started from additional greedy | `analyze.py` | `rq5_seeding` |
| CI builds | `analyze_ci.py` | `rq6_ci`, `rq6_ci_pairwise` |

`analyze.py` also writes other `rq*` tables and figures. They describe a first run on a sample of
100 faults and are not used in the paper.

**Note on the Kendall figure.** It needs the final orderings of the main run, which are too large
to include. Without them the script still finishes, but with a warning and an incomplete figure.
The computed values are in `results/rerun/kendall.csv`. Running `run_rerun.py` in full recreates
the orderings.

## Rerun the experiments

Times are for seven parallel workers on a laptop with an Intel Core i7-1165G7 and 16 GB of memory.
Use `--workers N` to change the number of workers. An interrupted run continues where it stopped
when the same command is given again.

| Experiment | Command | Time |
|---|---|---|
| Non-search prioritizers, greedy start, first sample | `python -I code/run_experiment.py code data/processed/d4jm runs/full` | about 2.5 days |
| Main search runs | `python -I code/run_rerun.py code data/processed/d4jm runs/rerun` | about 2 days |
| Tie-breaking | `python -I code/run_tiebreak.py code data/processed/d4jm runs/full runs/tiebreak` | 10 hours |
| Larger budget | `python -I code/run_budget.py code data/processed/d4jm runs/full runs/budget` | 76 hours |
| CI builds | `python -I code/run_ci_experiment.py code data/processed/rtp runs/ci` | about 4.5 hours |

Use an empty output folder for a fresh run. If a folder already holds the published results, the
script treats those runs as finished and skips them.

`run_tiebreak.py` and `run_budget.py` read their fault samples from `runs/full/design.json`, so
`runs/full` must exist first. The one from the published results is enough.

All runs are seeded, so APMC, APFD and APFDc should be the same again with the library versions
above. Run times will differ.

### Format of the raw results

Each line of `parts/worker-*.jsonl` is one run in JSON. The main fields for Defects4J are `bug`,
`technique`, `run`, `budget`, `evals` (evaluations used), `apmc`, `apfd`, `seconds` and `hist`
(best APMC during the search). `phase` names the experiment:

| `phase` | Experiment |
|---|---|
| `B` | Non-search prioritizers, 30 runs on all 346 faults |
| `R` | Main search runs, 5 runs on all 346 faults |
| `T` | Suite-order tie-breaking, 100 faults |
| `B50`, `B100` | 50,000 and 100,000 evaluations |
| `S` | Search started from additional greedy, 25 faults |
| `M`, `C` | First sample and an early budget test; not used in the paper's results |

## Data sources

The processed data are included. To rebuild them, download the original datasets:

| Dataset | Source | Licence |
|---|---|---|
| Defects4J+M | [khesoem/Defects4J-Plus-M](https://github.com/khesoem/Defects4J-Plus-M), commit `500d6e43` | MIT |
| RTPTorrent v1.1 | [Zenodo record 4046180](https://zenodo.org/records/4046180), MD5 `1f7fa822b0cf155bd007a94d1a24a336` | CC BY 4.0 |

Defects4J+M provides coverage for faults from [Defects4J](https://github.com/rjust/defects4j)
(MIT). Defects4J itself is not needed.

```
python -I code/preprocess_d4jm.py <folder containing the unpacked Defects4J+M folder> data/processed/d4jm
python -I code/preprocess_rtp.py <rtp-torrent-v11.zip> data/processed/rtp
python -I code/map_rtp_builds.py <rtp-torrent-v11.zip> data/processed/rtp
```

**Excluded faults.** 346 of the 357 faults in Defects4J+M are usable: Chart 26, Closure 123,
Lang 65, Math 106 and Time 26.

- Time-27 has an empty coverage file.
- In Closure 13, 26, 33, 66, 74, 90, 107, 108, 121 and 129, the failing test is missing from the
  coverage matrix, so APFD cannot be computed.

**Reading the data**

- In the Defects4J+M HDF5 files, `row` is the test and `column` is the method. A method counts as
  covered if the test executes any of its statements.
- Coverage in Defects4J+M was recorded on the faulty version of each program.
- RTPTorrent reports results per test class and Travis CI job. Jobs of the same build are grouped,
  and a prioritizer never sees jobs from the build it is prioritizing.

## Licence and citation

The licence of the code is in the `LICENSE` file. The processed data are derived from the datasets
above and remain under their original licences. If you use them, please cite the original datasets
as well.

If you use this package, please cite the paper:

```bibtex
@unpublished{khattab_tcp_metaheuristics,
  author = {Khattab, Hebatullah and Abu Salem, Amer},
  title  = {Do Metaphor-Based Metaheuristics Improve Test Case Prioritization?
            An Empirical Study on Real Faults and Continuous-Integration Builds},
  note   = {Manuscript},
  year   = {2026}
}
```

Contact: Hebatullah Khattab, h.awwad@zu.edu.jo
