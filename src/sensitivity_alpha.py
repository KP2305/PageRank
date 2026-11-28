"""Sensitivity to the damping factor alpha on the real subgraph (final project).

Owner: Krisha Patel.  Checked by: Krishnananda Das.
Run from the repository root:  python src/sensitivity_alpha.py

For each alpha in ALPHA_GRID we run the vectorized solver to tolerance 1e-12
and record:
  * the number of iterations and the worst-case bound log(eps/2)/log(alpha);
  * Spearman's rho with the alpha = 0.85 ranking and the top-10 overlap,
    i.e. how much the ranking itself depends on alpha.
This is also the real-data stress test: alpha = 0.99 against alpha = 0.85.
Writes figures/alpha_sensitivity.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import methods
from config import ALPHA, ALPHA_GRID, FIG_DIR, STRESS_ALPHA, TOL_REAL
from data_io import load_subgraph


def main():
    nodes, out_links = load_subgraph()
    n = len(nodes)
    src, dst = methods.my_outlinks_to_edges(out_links)
    x_ref, _ = methods.my_pagerank_edges(src, dst, n, ALPHA, TOL_REAL)
    top_ref = set(np.argsort(-x_ref)[:10])

    rows = []
    print(" alpha  iterations  bound log(eps/2)/log(alpha)  Spearman vs 0.85  top-10 overlap")
    for a in ALPHA_GRID:
        x, steps = methods.my_pagerank_edges(src, dst, n, a, TOL_REAL)
        bound = np.log(TOL_REAL / 2) / np.log(a)
        rho = spearmanr(x, x_ref)[0]
        overlap = len(top_ref & set(np.argsort(-x)[:10]))
        rows.append((a, len(steps), bound, rho, overlap))
        print(f"  {a:.2f}  {len(steps):10d}  {bound:27.0f}  {rho:16.4f}  {overlap:14d}")

    it = {a: k for a, k, *_ in rows}
    print(f"\nStress test: alpha = {STRESS_ALPHA} needs {it[STRESS_ALPHA]} iterations against "
          f"{it[ALPHA]} at alpha = {ALPHA} (ratio {it[STRESS_ALPHA] / it[ALPHA]:.1f}).")

    a, k, b, rho, ov = map(np.array, zip(*rows))
    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(a, k, "o-", label="observed iterations")
    ax[0].semilogy(a, b, "s--", label=r"worst-case bound $\log(\varepsilon/2)/\log\alpha$")
    ax[0].set_xlabel(r"damping factor $\alpha$")
    ax[0].set_ylabel("iterations to tolerance $10^{-12}$")
    ax[0].set_title("Convergence cost grows as $\\alpha \\to 1$")
    ax[0].legend()
    ax[0].grid(True, which="both", alpha=0.3)
    ax[1].plot(a, rho, "o-", label=r"Spearman $\rho$ vs $\alpha=0.85$")
    ax[1].plot(a, ov / 10, "s--", label="top-10 overlap / 10")
    ax[1].set_xlabel(r"damping factor $\alpha$")
    ax[1].set_ylabel("agreement with the $\\alpha = 0.85$ ranking")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("How much the ranking depends on $\\alpha$")
    ax[1].legend(loc="lower left")
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "alpha_sensitivity.png", dpi=150)
    plt.close(fig)
    print("Saved figures/alpha_sensitivity.png")


if __name__ == "__main__":
    main()
