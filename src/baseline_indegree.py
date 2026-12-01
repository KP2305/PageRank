"""Baseline comparison: PageRank vs ranking pages by in-degree (final project).

Owner: Krisha Patel.  Checked by: Krishnananda Das.
Run from the repository root:  python src/baseline_indegree.py

The simplest way to rank pages is to count in-links. PageRank also weighs
*who* links: an in-link from page j adds alpha * x_j / d_j. We measure how far
the two rankings agree on the 3,000-page subgraph:
  * Spearman's rho and Kendall's tau between the two score vectors;
  * top-k overlap |top_k(PageRank) & top_k(in-degree)| for k = 10, 100;
and, for PageRank's top pages, how much of each score comes from its single
largest in-link. Writes figures/baseline_indegree.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr

import methods
from config import ALPHA, FIG_DIR, TOL_REAL, TOP_K
from data_io import load_subgraph


def top_k_overlap(a, b, k):
    """Number of pages in both top-k lists (ties broken by page index)."""
    return len(set(np.argsort(-a, kind="stable")[:k])
               & set(np.argsort(-b, kind="stable")[:k]))


def main():
    nodes, out_links = load_subgraph()
    n = len(nodes)
    src, dst = methods.my_outlinks_to_edges(out_links)
    x, _ = methods.my_pagerank_edges(src, dst, n, ALPHA, TOL_REAL)
    indeg = np.bincount(dst, minlength=n)
    outdeg = np.bincount(src, minlength=n)

    rho = spearmanr(x, indeg)[0]
    tau = kendalltau(x, indeg)[0]
    print(f"Spearman rho (PageRank vs in-degree) = {rho:.3f}")
    print(f"Kendall tau                         = {tau:.3f}")
    for k in TOP_K:
        print(f"top-{k} overlap = {top_k_overlap(x, indeg.astype(float), k)} of {k}")

    order = np.argsort(-x)
    indeg_rank = np.empty(n, dtype=int)
    indeg_rank[np.argsort(-indeg, kind="stable")] = np.arange(1, n + 1)
    print("\nPageRank top 10:")
    print(" rank  page ID   PageRank   in-degree  in-degree rank  share from largest in-link")
    for r, j in enumerate(order[:10], start=1):
        linkers = src[dst == j]
        share = ALPHA * (x[linkers] / outdeg[linkers]).max() / x[j]
        print(f"{r:5d}  {nodes[j]:7d}  {x[j]:.6f}  {indeg[j]:9d}  {indeg_rank[j]:14d}  {share:9.1%}")

    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(indeg, x, "o", ms=3, alpha=0.4, label="pages")
    offsets = {1: (-8, -16), 2: (-70, 14), 3: (10, -16)}   # keep labels apart
    for r, j in enumerate(order[:3], start=1):
        ax.annotate(f"PageRank #{r}", (indeg[j], x[j]), textcoords="offset points",
                    xytext=offsets[r], fontsize=9,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="gray"))
    ax.set_xlabel("In-degree (number of in-links)")
    ax.set_ylabel(r"PageRank score $x^*_i$")
    ax.set_title(f"PageRank vs in-degree (n = {n}, Spearman $\\rho$ = {rho:.2f})")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "baseline_indegree.png", dpi=150)
    plt.close(fig)
    print("\nSaved figures/baseline_indegree.png")


if __name__ == "__main__":
    main()
