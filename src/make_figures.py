"""Regenerate the report figures and the numbers printed under them.

Owner: Krisha Patel.  Checked by: Krishnananda Das.
Run from the repository root:  python src/make_figures.py

  figures/q3_convergence.png                  four-page power-iteration error (Q3)
  figures/simulation_error_vs_sample_size.png random-surfer L1 error against N
  figures/real_convergence.png                successive differences on the real subgraph
(baseline_indegree.py, sensitivity_alpha.py, explore_snap.py and
check_simulation.py write the remaining figures.)
"""
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import methods
from config import (ALPHA, FIG_DIR, SAMPLE_SIZES, SEED, START_PAGE, TOL_REAL)
from data_io import load_subgraph
from simulate import FOUR_PAGE_LINKS, four_page_adjacency, simulate_surfer
from small_example import exact_gauss, exact_matrices

FIT_RANGE = (5, 40)      # Q3: fit log(e_k) over iterations 5..39 (before rounding floor)
N_ITER_PLOT = 100        # Q3: iterations shown in the plot


def q3_convergence():
    """Four-page error e_k = ||x_k - x*||_1 with x* from exact Gaussian elimination."""
    n = len(FOUR_PAGE_LINKS)
    alpha_exact = Fraction(ALPHA).limit_denominator(100)            # 17/20
    _, _, S_ex, _ = exact_matrices(FOUR_PAGE_LINKS, alpha_exact)
    M = [[(1 if i == j else 0) - alpha_exact * S_ex[i][j] for j in range(n)] for i in range(n)]
    x_star = np.array([float(v) for v in exact_gauss(M, [(1 - alpha_exact) / n] * n, verbose=False)])

    _, G = methods.my_google_matrix(four_page_adjacency(), ALPHA)
    x = np.ones(n) / n
    errors = []
    for _ in range(N_ITER_PLOT):
        errors.append(np.abs(x - x_star).sum())
        x = methods.my_pagerank_step(G, x)
    errors = np.array(errors)

    k = np.arange(N_ITER_PLOT)
    lo, hi = FIT_RANGE
    slope, intercept = np.polyfit(k[lo:hi], np.log(errors[lo:hi]), 1)
    lam2 = np.sort(np.abs(np.linalg.eigvals(G)))[-2]                # check only
    print(f"Q3: fitted slope over k = {lo}..{hi - 1}: {slope:.7f}; "
          f"log|lambda_2| = {np.log(lam2):.7f}; log(alpha) = {np.log(ALPHA):.7f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(k, errors, "o-", ms=3, label="Observed error")
    ax.semilogy(k[lo:hi], np.exp(intercept + slope * k[lo:hi]), "--", lw=2,
                label=f"Fitted line (slope = {slope:.6f})")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"$\|x_k - x^*\|_1$")
    ax.set_title("PageRank Power Iteration Convergence (four-page graph)")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q3_convergence.png", dpi=300)
    plt.close(fig)


def sample_size_experiment():
    """L1 error of random-surfer visit frequencies for each N (same seed and start)."""
    errors = []
    for N in SAMPLE_SIZES:
        _, freq, x_true = simulate_surfer(N, seed=SEED, alpha=ALPHA, start=START_PAGE)
        errors.append(np.abs(freq - x_true).sum())
        print(f"Monte Carlo: N = {N:>9,}  L1 error = {errors[-1]:.8f}")
    slope = np.polyfit(np.log10(SAMPLE_SIZES), np.log10(errors), 1)[0]
    print(f"Monte Carlo: log-log slope = {slope:.3f} (theory -1/2)")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.loglog(SAMPLE_SIZES, errors, "o-", ms=7, label="observed L1 error")
    ref = errors[0] * (np.array(SAMPLE_SIZES) / SAMPLE_SIZES[0]) ** -0.5
    ax.loglog(SAMPLE_SIZES, ref, ":", color="gray", label=r"reference slope $-1/2$")
    ax.set_xlabel("Number of Random Surfer Steps (N)")
    ax.set_ylabel("L1 Error")
    ax.set_title("Simulation Error vs. Sample Size")
    ax.grid(True, which="both", ls="--", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "simulation_error_vs_sample_size.png", dpi=200)
    plt.close(fig)


def real_convergence():
    """Successive differences ||x_{k+1} - x_k||_1 on the 3,000-page subgraph."""
    nodes, out_links = load_subgraph()
    src, dst = methods.my_outlinks_to_edges(out_links)
    _, steps = methods.my_pagerank_edges(src, dst, len(nodes), ALPHA, TOL_REAL)
    k = np.arange(1, len(steps) + 1)
    tail = k > 20                                                   # asymptotic part
    rate = np.exp(np.polyfit(k[tail], np.log(steps[tail]), 1)[0])
    print(f"Real data: {len(steps)} iterations; observed contraction factor per step = "
          f"{rate:.4f} (bound alpha = {ALPHA})")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(k, steps, "-", label=r"$\|x_{k+1} - x_k\|_1$")
    ax.semilogy(k, 2 * ALPHA ** k, "--", label=r"worst-case bound $2\alpha^k$")
    ax.axhline(TOL_REAL, color="gray", ls=":", label=r"tolerance $10^{-12}$")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("successive difference (L1)")
    ax.set_title(f"Power iteration on the web-Stanford subgraph (n = {len(nodes)}, "
                 f"$\\alpha$ = {ALPHA})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "real_convergence.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    q3_convergence()
    sample_size_experiment()
    real_convergence()
    print("Saved q3_convergence.png, simulation_error_vs_sample_size.png, "
          "real_convergence.png in figures/")


if __name__ == "__main__":
    main()
