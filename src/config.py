"""Shared settings for every script (one place to change parameters).

The values below are the ones used in Iterations 2 and 3 and in the final
report. Paths are built relative to the repository, so the scripts run from
any working directory and need no Colab or absolute paths.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent      # repository root
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
RAW_SNAP_FILE = DATA_DIR / "web-Stanford.txt.gz"   # downloaded, not committed
SUBGRAPH_FILE = DATA_DIR / "bfs_subgraph.npz"      # 3,000-page BFS subgraph
SNAP_URL = "https://snap.stanford.edu/data/web-Stanford.txt.gz"

# ---------------------------------------------------------------- model
ALPHA = 0.85            # damping factor (Google's value; Iteration 2, Assumption 3)
SEED = 0                # every random experiment uses np.random.default_rng(SEED)
START_PAGE = 0          # random-surfer start page (Iteration 2)

# ---------------------------------------------------------------- stopping rules
TOL_SMALL = 1e-13       # four- and six-page graphs: ||x_{k+1} - x_k||_1 < TOL_SMALL
TOL_REAL = 1e-12        # 3,000-page subgraph
MAX_ITER = 100_000

# ---------------------------------------------------------------- experiments
SUBGRAPH_SIZE = 3000
SAMPLE_SIZES = (1_000, 10_000, 100_000, 1_000_000)   # random-surfer steps N
ALPHA_GRID = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99)
STRESS_ALPHA = 0.99
TOP_K = (10, 100)       # top-k overlap used in the baseline comparison
