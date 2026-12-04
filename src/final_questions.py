"""Experiments behind the answers to the final-report questions (Q2 to Q5).

Run from the repository root:   python src/final_questions.py
Needs only data/bfs_subgraph.npz.  Prints everything and saves it in
results/final_questions.txt; figures go to figures/.

  A. Q2  Convergence rate: second eigenvalue of S on the real subgraph,
         |lambda_2(G)| = alpha * |mu_2|, and the iteration counts it predicts
         for each alpha, against the iterations we observe.
  B. Q3  Sensitivity to alpha: Kendall's tau (and Spearman) between the
         rankings for every pair of alpha values, on all pages and on the
         top-100 pages.
  C. Q4  PageRank against in-degree and HITS (from scratch): rank
         correlations, top-k overlap, where they disagree, and why.
  D. Q5  Link farm attack on one page, and a TrustRank-style defense that
         teleports only to trusted seed pages.
  E. Q5  Incremental update: warm start from the old PageRank after adding
         edges, against recomputing from the uniform vector.

No random numbers except in part E, which uses np.random.default_rng(SEED).
"""
import io
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import kendalltau, spearmanr

import methods
from config import ALPHA, ALPHA_GRID, FIG_DIR, RESULTS_DIR, SEED, TOL_REAL
from data_io import load_subgraph


# ---------------------------------------------------------------- helpers
def pagerank_general(src, dst, n, alpha, tol=TOL_REAL, x0=None, v=None,
                     max_iter=100_000):
    """Sparse power iteration with an optional start vector x0 and teleport
    vector v (default: uniform).  Dangling pages also jump according to v.
    With x0 = v = uniform it is exactly methods.my_pagerank_edges.
    Returns (x, iterations)."""
    d = np.bincount(src, minlength=n).astype(float)
    w = 1.0 / d[src]
    dang = d == 0
    v = np.full(n, 1.0 / n) if v is None else v
    x = np.full(n, 1.0 / n) if x0 is None else x0.copy()
    for k in range(1, max_iter + 1):
        y = np.bincount(dst, weights=x[src] * w, minlength=n)
        y = alpha * (y + x[dang].sum() * v) + (1 - alpha) * v
        delta = np.abs(y - x).sum()
        x = y
        if delta < tol:
            return x, k
    raise RuntimeError("no convergence")


def hits(src, dst, n, tol=1e-12, max_iter=50_000):
    """HITS by power iteration: authority a = A h, hub h = A^T a, each scaled
    to unit Euclidean length.  A[i, j] = 1 means page j links to page i.
    Returns (authority, hub, iterations)."""
    h = np.full(n, 1.0 / np.sqrt(n))
    for k in range(1, max_iter + 1):
        a = np.bincount(dst, weights=h[src], minlength=n)
        a /= np.linalg.norm(a)
        h_new = np.bincount(src, weights=a[dst], minlength=n)
        h_new /= np.linalg.norm(h_new)
        done = np.abs(h_new - h).sum() < tol
        h = h_new
        if done:
            break
    a = np.bincount(dst, weights=h[src], minlength=n)
    a /= np.linalg.norm(a)
    return a, h, k


def rank_of(scores):
    """rank[i] = 1 for the highest score."""
    r = np.empty(len(scores), dtype=int)
    r[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return r


def tau(x, y):
    return kendalltau(x, y)[0]


def closed_classes(src, dst, n):
    """Groups of pages that the surfer can never leave through a link.

    A strongly connected group is closed if no link leaves it and it holds no
    dangling page (a dangling page jumps to every page).  Returns
    (boolean mask of the pages in closed groups, list of group sizes)."""
    graph = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    count, label = connected_components(graph, directed=True, connection="strong")
    leaves = np.zeros(count, dtype=bool)
    cross = label[src] != label[dst]
    leaves[label[src[cross]]] = True
    dangling = np.bincount(src, minlength=n) == 0
    has_dangling = np.zeros(count, dtype=bool)
    has_dangling[label[dangling]] = True
    closed = np.where(~leaves & ~has_dangling)[0]
    sizes = np.bincount(label, minlength=count)[closed]
    return np.isin(label, closed), [int(z) for z in sizes]


def dense_S(src, dst, n):
    A = np.zeros((n, n))
    A[dst, src] = 1.0
    d = A.sum(axis=0)
    return np.where(d > 0, A / np.where(d == 0, 1, d), 1.0 / n), A


# ---------------------------------------------------------------- main
def main():
    nodes, out_links = load_subgraph()
    n = len(nodes)
    src, dst = methods.my_outlinks_to_edges(out_links)
    src, dst = np.asarray(src), np.asarray(dst)
    m = len(src)
    x_ref, steps_ref = methods.my_pagerank_edges(src, dst, n, ALPHA, TOL_REAL)
    x_chk, k_chk = pagerank_general(src, dst, n, ALPHA)
    print(f"n = {n}, m = {m}; helper solver vs methods.my_pagerank_edges: "
          f"max diff {np.abs(x_chk - x_ref).max():.1e}, iterations {k_chk} "
          f"(reference {len(steps_ref)})")
    FIG_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------ A. Q2 spectral rate
    print("\n=== A. Q2: convergence rate and the second eigenvalue ===")
    S, A = dense_S(src, dst, n)
    mods = np.sort(np.abs(np.linalg.eigvals(S)))[::-1]
    n_unit = int((mods > 1 - 1e-9).sum())
    below = mods[mods <= 1 - 1e-9].max()
    in_closed, closed_sizes = closed_classes(src, dst, n)
    print(f"Eigenvalues of S with modulus 1: {n_unit} (so |mu_2| = 1); "
          f"largest modulus below 1: {below:.4f}")
    print(f"Closed groups of pages (no link leaves, no dangling page): "
          f"{len(closed_sizes)} groups with {sum(closed_sizes)} pages, sizes {sorted(closed_sizes)}")
    print(f"PageRank mass inside the closed groups at alpha = {ALPHA}: "
          f"{x_ref[in_closed].sum() * 100:.1f}%")
    print(f"Hence |lambda_2(G)| = alpha * |mu_2| = alpha. Ratio of the last two successive "
          f"differences at alpha = {ALPHA}: {steps_ref[-1] / steps_ref[-2]:.4f}")
    print("\n alpha  iterations  k*ln(1/alpha)  worst-case bound  iterations/bound")
    for a in ALPHA_GRID:
        steps = methods.my_pagerank_edges(src, dst, n, a, TOL_REAL)[1]
        b = np.log(TOL_REAL / 2) / np.log(a)
        print(f"  {a:.2f}  {len(steps):10d}  {len(steps) * np.log(1 / a):13.2f}  "
              f"{b:16.0f}  {len(steps) / b:16.2f}")
    print(f"For comparison ln(1/eps) = {np.log(1 / TOL_REAL):.2f}.")

    # ------------------------------------------------ B. Q3 Kendall tau
    print("\n=== B. Q3: Kendall's tau between rankings for different alpha ===")
    grid = list(ALPHA_GRID)
    X = {a: methods.my_pagerank_edges(src, dst, n, a, TOL_REAL)[0] for a in grid}
    T = np.array([[tau(X[a], X[b]) for b in grid] for a in grid])
    head = np.argsort(-x_ref)[:100]
    print("Kendall tau-b, all 3,000 pages (rows and columns are alpha):")
    print("        " + "".join(f"{b:7.2f}" for b in grid))
    for a, row in zip(grid, T):
        print(f"  {a:.2f}  " + "".join(f"{t:7.3f}" for t in row))
    top10_ref, top100_ref = set(np.argsort(-x_ref)[:10]), set(head)
    print("\n alpha  tau vs 0.85  Spearman vs 0.85  tau on top-100  top-10  top-100")
    for a in grid:
        x = X[a]
        t_all = tau(x, x_ref)
        s_all = spearmanr(x, x_ref)[0]
        t_head = tau(x[head], x_ref[head])
        o10 = len(top10_ref & set(np.argsort(-x)[:10]))
        o100 = len(top100_ref & set(np.argsort(-x)[:100]))
        print(f"  {a:.2f}  {t_all:11.4f}  {s_all:16.4f}  {t_head:14.4f}  {o10:6d}  {o100:7d}")
    adj = [tau(X[grid[i]], X[grid[i + 1]]) for i in range(len(grid) - 1)]
    print("Adjacent-alpha tau: " + ", ".join(f"{grid[i]:.2f}->{grid[i+1]:.2f}: {adj[i]:.3f}"
                                              for i in range(len(adj))))
    print("PageRank mass inside the closed groups: " + ", ".join(
        f"alpha {a:.2f}: {X[a][in_closed].sum() * 100:.1f}%" for a in grid))
    r85, r99 = rank_of(X[0.85]), rank_of(X[0.99])
    moved = np.argsort(-x_ref)[:10]
    print("Top-10 pages at alpha = 0.85 and their rank at alpha = 0.99: "
          + ", ".join(f"{int(nodes[i])}: {r85[i]}->{r99[i]}" for i in moved))

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(T, vmin=T.min(), vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(grid)), [f"{a:.2f}" for a in grid])
    ax.set_yticks(range(len(grid)), [f"{a:.2f}" for a in grid])
    for i in range(len(grid)):
        for j in range(len(grid)):
            ax.text(j, i, f"{T[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if T[i, j] < 0.85 else "black")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(r"Kendall's $\tau$ between PageRank rankings")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kendall_alpha.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------ C. Q4 in-degree, HITS
    print("\n=== C. Q4: PageRank against in-degree and HITS ===")
    indeg = np.bincount(dst, minlength=n).astype(float)
    outdeg = np.bincount(src, minlength=n).astype(float)
    auth, hub, k_hits = hits(src, dst, n)
    w_eig, V = np.linalg.eigh(A @ A.T)            # independent check of HITS
    v_top = np.abs(V[:, -1])
    cos = float(v_top @ auth / (np.linalg.norm(v_top) * np.linalg.norm(auth)))
    print(f"HITS power iteration: {k_hits} iterations; top two eigenvalues of A A^T: "
          f"{w_eig[-1]:.2f} and {w_eig[-2]:.2f}; cosine with the dense eigenvector "
          f"{cos:.8f}")
    measures = {"PageRank": x_ref, "in-degree": indeg, "HITS authority": auth}
    names = list(measures)
    print("\n                         Kendall tau   Spearman rho   top-10   top-100")
    for i in range(3):
        for j in range(i + 1, 3):
            u, w = measures[names[i]], measures[names[j]]
            o10 = len(set(np.argsort(-u)[:10]) & set(np.argsort(-w)[:10]))
            o100 = len(set(np.argsort(-u)[:100]) & set(np.argsort(-w)[:100]))
            print(f"{names[i]:>14} vs {names[j]:<15}{tau(u, w):7.3f}   "
                  f"{spearmanr(u, w)[0]:12.3f}   {o10:5d}   {o100:6d}")
    print(f"HITS hub vs out-degree: tau = {tau(hub, outdeg):.3f}")

    rp, ri, ra = rank_of(x_ref), rank_of(indeg), rank_of(auth)
    print("\nTop 10 by each measure (page ID: ranks PageRank / in-degree / HITS authority)")
    for name, sc in measures.items():
        print(f"  {name}:")
        for i in np.argsort(-sc)[:10]:
            print(f"    {int(nodes[i]):7d}  PR {rp[i]:4d}  indeg {ri[i]:4d}  "
                  f"HITS {ra[i]:4d}   (in-degree {int(indeg[i])}, out-degree {int(outdeg[i])})")

    def share(sc, k):
        return np.sort(sc)[::-1][:k].sum() / sc.sum()
    print("\nShare of the total score held by the top 10 / top 100 pages:")
    for name, sc in measures.items():
        print(f"  {name:>14}: {share(sc, 10) * 100:5.1f}% / {share(sc, 100) * 100:5.1f}%")
    nz_auth = int((auth > 1e-9 * auth.max()).sum())
    print(f"Pages with non-negligible HITS authority (> 1e-9 of the maximum): {nz_auth} of {n}")
    top_h = np.argsort(-auth)[:10]
    inside = int(A[np.ix_(top_h, top_h)].sum())
    top_p = np.argsort(-x_ref)[:10]
    inside_p = int(A[np.ix_(top_p, top_p)].sum())
    print(f"Links among the 10 top HITS authorities: {inside}; among the 10 top PageRank pages: {inside_p}")
    # community structure behind the HITS ranking
    rh = rank_of(hub)
    sets = [set(src[dst == i].tolist()) for i in np.argsort(-auth)[2:10]]
    common, union = set.intersection(*sets), set.union(*sets)
    union_list = sorted(union)
    print(f"HITS authorities ranked 3-10: each has {[len(t) for t in sets][0]} in-links; "
          f"{len(common)} in-linkers are shared by all eight, {len(union)} in total; "
          f"those {len(union)} hub pages hold {hub[union_list].sum() / hub.sum() * 100:.0f}% of the "
          f"hub score (hub score normalized to sum 1)")
    print(f"Median PageRank rank of those hub pages: {int(np.median(rp[union_list]))} of {n}")
    print("PageRank top-5 pages: median hub rank and median out-degree of their in-linkers")
    for i in np.argsort(-x_ref)[:5]:
        ins = src[dst == i]
        print(f"    page {int(nodes[i]):7d}: PR rank {rp[i]}, HITS rank {ra[i]}, "
              f"in-linkers' median hub rank {int(np.median(rh[ins]))}, "
              f"median out-degree {np.median(outdeg[ins]):.0f}")
    # pages where the measures disagree most
    d_pa = np.abs(rp - ra)
    worst = np.argsort(-d_pa)[:5]
    print("Largest rank gaps between PageRank and HITS authority:")
    for i in worst:
        print(f"    page {int(nodes[i]):7d}: PageRank rank {rp[i]:4d}, HITS rank {ra[i]:4d}, "
              f"in-degree {int(indeg[i])}, out-degree {int(outdeg[i])}")

    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    pos = auth > 1e-12
    ax.loglog(x_ref[pos], auth[pos], ".", alpha=0.35, markersize=4)
    ax.set_xlabel("PageRank score")
    ax.set_ylabel("HITS authority score")
    ax.set_title(rf"PageRank vs HITS ($\tau={tau(x_ref, auth):.2f}$)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pagerank_vs_hits.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------ D. Q5 link farm
    print("\n=== D. Q5: link farm and a TrustRank-style defense ===")
    order = np.argsort(-x_ref)
    target = int(order[1499])                       # a median-ranked page
    seeds = order[:30]                              # trusted seeds, chosen before the attack
    r_before = 1 + int((x_ref > x_ref[target]).sum())
    print(f"Target page {int(nodes[target])}: PageRank rank {r_before} of {n} "
          f"(score {x_ref[target]:.2e}) before the attack.")
    v_seed0 = np.zeros(n); v_seed0[seeds] = 1.0 / len(seeds)
    x_t0, _ = pagerank_general(src, dst, n, ALPHA, v=v_seed0)
    print(f"Trusted seeds = the 30 top pages. Target rank with seed teleport, no farm: "
          f"{rank_of(x_t0)[target]}")
    print("\n farm pages  PageRank rank of target  (score)       seed-teleport rank  (score)")
    for k in (0, 50, 200, 1000):
        new_src = np.concatenate([src, np.arange(n, n + k), np.full(k, target)])
        new_dst = np.concatenate([dst, np.full(k, target), np.arange(n, n + k)])
        n2 = n + k
        x2, _ = pagerank_general(new_src, new_dst, n2, ALPHA)
        v2 = np.zeros(n2); v2[seeds] = 1.0 / len(seeds)
        x2t, _ = pagerank_general(new_src, new_dst, n2, ALPHA, v=v2)
        r_pr = 1 + int((x2[:n] > x2[target]).sum())
        r_tr = 1 + int((x2t[:n] > x2t[target]).sum())
        print(f"  {k:9d}  {r_pr:22d}  ({x2[target]:.2e})   {r_tr:17d}  ({x2t[target]:.2e})")

    # detection: PageRank mass that does not come from trusted pages
    k = 1000
    f_src = np.concatenate([src, np.arange(n, n + k), np.full(k, target)])
    f_dst = np.concatenate([dst, np.full(k, target), np.arange(n, n + k)])
    n2 = n + k
    p_plain, _ = pagerank_general(f_src, f_dst, n2, ALPHA)
    v2 = np.zeros(n2); v2[seeds] = 1.0 / len(seeds)
    p_trust, _ = pagerank_general(f_src, f_dst, n2, ALPHA, v=v2)
    ratio = p_trust / p_plain                      # small = score not backed by trusted pages
    top50 = np.argsort(-p_plain)[:50]
    smaller = int((ratio[top50] < ratio[target]).sum())
    print(f"\nWith {k} farm pages: target plain/trust scores {p_plain[target]:.3e} / "
          f"{p_trust[target]:.3e}, trust-to-plain ratio {ratio[target]:.1e}.")
    print(f"Among the 50 highest-PageRank pages, the median trust-to-plain ratio is "
          f"{np.median(ratio[top50]):.2f}; the number of them with a ratio below the "
          f"target's is {smaller} (0 means the target has the smallest ratio of the 50).")
    print(f"Farm pages: median trust-to-plain ratio {np.median(ratio[n:]):.1e}.")

    # ------------------------------------------------ E. Q5 incremental
    print("\n=== E. Q5: incremental update by warm start ===")
    rng = np.random.default_rng(SEED)
    existing = set((src.astype(np.int64) * n + dst).tolist())
    print(" new edges  fraction of m   cold start   warm start   saving   ||x_old - x_new||_1")
    for frac in (0.001, 0.01, 0.05):
        add = max(1, int(round(frac * m)))
        new = set()
        while len(new) < add:
            s, d = int(rng.integers(n)), int(rng.integers(n))
            key = s * n + d
            if s != d and key not in existing and key not in new:
                new.add(key)
        ns = np.array([key // n for key in new]); nd = np.array([key % n for key in new])
        s2, d2 = np.concatenate([src, ns]), np.concatenate([dst, nd])
        x_new, k_cold = pagerank_general(s2, d2, n, ALPHA)
        x_warm, k_warm = pagerank_general(s2, d2, n, ALPHA, x0=x_ref)
        assert np.abs(x_new - x_warm).max() < 1e-10
        print(f"  {add:8d}  {frac * 100:11.1f}%  {k_cold:11d}  {k_warm:11d}  "
              f"{(1 - k_warm / k_cold) * 100:5.0f}%   {np.abs(x_ref - x_new).sum():.4f}")
    print("\nDone.")


class _Tee(io.TextIOBase):
    """Print to the screen and keep a copy to save in results/."""

    def __init__(self):
        self.buf = io.StringIO()

    def write(self, text):
        self.buf.write(text)
        sys.__stdout__.write(text)
        return len(text)


if __name__ == "__main__":
    tee = _Tee()
    sys.stdout = tee
    try:
        main()
    finally:
        sys.stdout = sys.__stdout__
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "final_questions.txt").write_text(tee.buf.getvalue())
