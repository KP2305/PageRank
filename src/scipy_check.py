"""Library check on the real subgraph: from-scratch PageRank vs SciPy.

Owner: Krisha Patel.  Checked by: Krishnananda Das.
Run from the repository root:  python src/scipy_check.py

Three independent references, all with the same dangling and teleport rules:
  1. SciPy sparse power iteration (scipy.sparse CSR matrix-vector products);
  2. SciPy direct solve of the linear system (I - alpha S) x = (1 - alpha)/n 1
     (report, Q2) with scipy.linalg.solve on the dense 3,000 x 3,000 matrix;
  3. the vectorized from-scratch solver my_pagerank_edges.
Differences of order 1e-16 or smaller are floating-point rounding.
"""
import time

import numpy as np
import scipy.linalg
import scipy.sparse as sp

import methods
from config import ALPHA, MAX_ITER, TOL_REAL
from data_io import load_subgraph


def scipy_power_iteration(P, dangling, alpha=ALPHA, tol=TOL_REAL, max_iter=MAX_ITER):
    """Power iteration with a SciPy CSR matrix P = A D^{-1} (dangling columns 0)."""
    n = P.shape[0]
    x = np.ones(n) / n
    for k in range(1, max_iter + 1):
        x_new = alpha * (P @ x + x[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(x_new - x).sum() < tol:
            return x_new, k
        x = x_new
    raise RuntimeError("SciPy power iteration did not converge.")


def main():
    nodes, out_links = load_subgraph()
    n = len(nodes)
    src, dst = methods.my_outlinks_to_edges(out_links)
    d = np.bincount(src, minlength=n)
    dangling = d == 0

    # P = A D^{-1}: column j of A divided by d_j (dangling columns stay zero)
    P = sp.csr_matrix((1.0 / d[src], (dst, src)), shape=(n, n))

    x_mine, steps = methods.my_pagerank_outlinks(out_links, ALPHA, TOL_REAL)
    x_vec, steps_vec = methods.my_pagerank_edges(src, dst, n, ALPHA, TOL_REAL)
    x_sp, k_sp = scipy_power_iteration(P, dangling)

    # Dense S (fine for n = 3,000; never done for the full web)
    S = P.toarray()
    S[:, dangling] = 1.0 / n
    x_solve = scipy.linalg.solve(np.eye(n) - ALPHA * S, np.full(n, (1 - ALPHA) / n))

    print(f"Subgraph: n = {n}, m = {len(src)}, dangling = {int(dangling.sum())}")
    print(f"Iterations: from-scratch loop {len(steps)}, vectorized {len(steps_vec)}, "
          f"SciPy sparse {k_sp}\n")
    print("max |difference| between PageRank vectors:")
    methods.report("loop vs SciPy sparse iteration", x_mine, x_sp)
    methods.report("loop vs SciPy direct solve", x_mine, x_solve)
    methods.report("vectorized vs loop", x_vec, x_mine)
    methods.report("vectorized vs SciPy direct solve", x_vec, x_solve)
    print(f"\nmachine epsilon x largest score = {np.finfo(float).eps * x_mine.max():.1e}")
    t0 = time.perf_counter()
    methods.my_pagerank_outlinks(out_links, ALPHA, TOL_REAL)
    t1 = time.perf_counter()
    methods.my_pagerank_edges(src, dst, n, ALPHA, TOL_REAL)
    t2 = time.perf_counter()
    print(f"run time: loop over pages {t1 - t0:.3f} s, vectorized {t2 - t1:.3f} s "
          f"(speed-up x{(t1 - t0) / (t2 - t1):.0f})")
    print("Same top-10 pages in all methods:",
          all(np.array_equal(np.argsort(-x_mine)[:10], np.argsort(-y)[:10])
              for y in (x_sp, x_solve, x_vec)))


if __name__ == "__main__":
    main()
