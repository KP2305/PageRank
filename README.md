# PageRank: Ranking Web Pages with Eigenvectors

**DS 5020: Linear Algebra and Probability for Data Science, Fall 2026 (Dr. Fatema Nafa)**
**Team 10:** Krisha Patel and Krishnananda Das

We model the web as a directed graph and rank pages by the stationary distribution of a
random surfer, the eigenvector of the Google matrix $G=\alpha S+\frac{1-\alpha}{n}\mathbf{1}\mathbf{1}^\top$
for the eigenvalue 1. Every step (link matrix, Google matrix, power iteration, Gaussian
elimination, sparse PageRank) is implemented from scratch with NumPy and checked against
exact fractions, `numpy.linalg.eig` and SciPy. We test it on a four-page worked example, a
six-page simulation with a known answer, and a 3,000-page subgraph of the real
SNAP web-Stanford graph, where we also compare PageRank with an in-degree baseline and
study the effect of the damping factor $\alpha$.

## Quick start

```bash
git clone https://github.com/KP2305/PageRank.git
cd PageRank
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_all.py          # reproduces the main experiments and report figures
python -m pytest tests/        # unit tests (41 tests)
```

Python 3.9 or newer is required. `run_all.py` needs only the committed file
`data/bfs_subgraph.npz`; no download is necessary to reproduce the main experiments.
The separate SNAP exploration script (`explore_snap.py`) requires downloading the raw
dataset first. Output from `run_all.py` is saved in `results/` for comparison with the report.

## Data

| | |
|---|---|
| Source | SNAP **web-Stanford**, https://snap.stanford.edu/data/web-Stanford.html |
| Citation | J. Leskovec, K. Lang, A. Dasgupta, M. Mahoney. *Community Structure in Large Networks.* Internet Mathematics 6(1), 2009 |
| Full graph | 281,903 pages (nodes), 2,312,497 hyperlinks (directed edges); edge list `FromNodeId ToNodeId` |
| Subgraph used | 3,000 pages from a breadth-first crawl starting at the page with the most in-links; 32,667 edges; 251 dangling pages |
| Terms of use | See the SNAP dataset page above. We do not redistribute the raw file; only the 52 KB derived subgraph is committed |
| Committed | `data/bfs_subgraph.npz` (52 KB). The raw file (about 9 MB gzipped) is **not** committed |

Preprocessing: the edge list has no missing values, duplicate edges or self-loops, so
no rows are removed. The only reduction is the deterministic breadth-first selection of
3,000 pages, keeping every edge whose endpoints are both selected. PageRank is an
unsupervised ranking with no fitted parameters, so there is no train/test split.

To rebuild the subgraph from the raw data:

```bash
python src/download_data.py        # downloads data/web-Stanford.txt.gz
python src/build_subgraph.py       # rewrites data/bfs_subgraph.npz (same file every run)
python src/explore_snap.py --rule bfs   # summary statistics and degree plot
```

## Repository structure

```
src/
  config.py                 all parameters (alpha, tolerances, seed, sample sizes) and paths
  methods.py                from-scratch functions, one per algorithm step (NumPy only)
  simulate.py               four- and six-page webs, exact six-page truth, random surfer
  data_io.py                loads the subgraph and maps SNAP IDs to local indices 0..n-1
  small_example.py          four-page worked example in exact fractions (Q1, Q2, Q4)
  check_assumptions_sim.py  eight Iteration 2 assumption checks on the six-page web
  check_simulation.py       six-page truth vs power iteration, Gaussian elimination, eig; alpha = 0.99
  run_real.py               PageRank of the 3,000-page subgraph, top 10 pages
  scipy_check.py            real data: from-scratch vs SciPy sparse iteration and SciPy direct solve; timing
  baseline_indegree.py      baseline: PageRank vs in-degree ranking
  sensitivity_alpha.py      alpha sweep on the real data (iterations and ranking stability)
  final_questions.py        final report questions Q2-Q5 experiments
  make_figures.py           Q3 convergence, Monte Carlo error vs N, real-data convergence
  download_data.py, build_subgraph.py, explore_snap.py   data acquisition and exploration
  pagerank_simulation.py    Iteration 2 six-page simulation (kept for reference)
  run_all.py                runs every script above and saves outputs in results/
tests/                      test_methods.py (known answers, dangling pages, invalid input), test_simulate.py, conftest.py
data/                       bfs_subgraph.npz (raw SNAP file is downloaded here, git-ignored)
figures/                    every figure is produced by a script in src/
results/                    saved output of run_all.py (created when you run it)
docs/                       Iteration 2 and 3 reports, final report (PDF), project plan, SNAP summaries
```

## Reproducing the results

| Result | Command | Value |
|---|---|---|
| Four-page exact PageRank | `python src/small_example.py` | $x^*=\frac{1}{216247}(70760,45600,64980,34907)$, $Gx^*-x^*=0$ exactly |
| Four-page eigenvalue bound | `python src/small_example.py` | $\lvert\lambda_2(G)\rvert=0.4763\le\alpha=0.85$ |
| Q3 convergence slope | `python src/make_figures.py` | $-0.7400$ vs $\log\lvert\lambda_2\rvert=-0.7418$ |
| Six-page solvers vs eig | `python src/check_simulation.py` | max difference $<10^{-14}$; 39 iterations |
| Six-page assumption checks | `python src/check_assumptions_sim.py` | 7 pass, 1 not applicable |
| Monte Carlo error vs N | `python src/make_figures.py` | $0.0420\to0.0017$ for $N=10^3\to10^6$; slope $-0.48$ |
| Real data PageRank | `python src/run_real.py` | 137 iterations; top page 226411 (score 0.0296) |
| Real data vs SciPy | `python src/scipy_check.py` | $8.67\times10^{-19}$ (sparse iteration); vectorized solver about 65x faster in our run (timing varies by machine) |
| Baseline (in-degree) | `python src/baseline_indegree.py` | Spearman $\rho=0.715$; top-10 overlap 7/10 |
| Stress test, real data | `python src/sensitivity_alpha.py` | $\alpha=0.99$: 2,045 iterations vs 137 at $\alpha=0.85$ |

Randomness is used only in the random-surfer simulation, always with
`np.random.default_rng(0)` (`SEED` in `config.py`). Small differences in the last digits
(around $10^{-16}$) can appear on other machines because of floating-point rounding.

## Team and contributions

| Member | Main contributions |
|---|---|
| Krisha Patel | `methods.py` (from-scratch and vectorized solvers), real-data run, SciPy check, Monte Carlo experiment, damping-factor stress test and sensitivity, in-degree baseline, figures, `run_all.py`, Q3 and Q5 |
| Krishnananda Das | Four-page worked example, `simulate.py`, assumption checks, SNAP exploration and subgraph, data download and rebuild scripts, unit tests, README, Q1, Q2 and Q4 |

Each member checked the other's work.
