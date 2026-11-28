"""From-scratch PageRank functions (NumPy only).

Owner: Krisha Patel.  Checked by: Krishnananda Das.

One function per numbered step of the algorithm in the report. numpy.linalg
and SciPy are used elsewhere only to *check* these functions.

Conventions (report, Section "Notation"):
    A[i, j] = 1 if page j links to page i  (column j = out-links of page j)
    d_j     = sum_i A[i, j]                (out-degree of page j)
    S       = column-stochastic link matrix, dangling columns = 1/n
    G       = alpha * S + (1 - alpha)/n * 1 1^T
"""
import numpy as np


# Equation: d_j = sum_i A[i,j]
def my_out_degrees(A):
    """Out-degree of every page.

    Parameters
    ----------
    A : array_like, shape (n, n)
        Adjacency matrix with A[i, j] = 1 if page j links to page i.

    Returns
    -------
    d : ndarray, shape (n,)
        d[j] = number of out-links of page j (column sums of A).
    """
    A = np.asarray(A, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    return np.sum(A, axis=0)


# Equation:
# S[i,j] = A[i,j]/d_j, when d_j > 0
# S[i,j] = 1/n, when d_j = 0
def my_link_matrix(A):
    """Column-stochastic link matrix S (report, Q1 / Theorem 1).

    Parameters
    ----------
    A : array_like, shape (n, n)

    Returns
    -------
    S : ndarray, shape (n, n)
        Non-dangling columns of A divided by their out-degree; dangling
        columns (d_j = 0) replaced by the uniform vector (1/n) 1.
    """
    A = np.asarray(A, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    n = A.shape[0]
    d = my_out_degrees(A)

    S = np.zeros((n, n), dtype=float)

    for j in range(n):
        if d[j] > 0:
            S[:, j] = A[:, j] / d[j]
        else:
            S[:, j] = 1.0 / n

    return S


# Equation: G = alpha*S + ((1-alpha)/n)*11^T
def my_google_matrix(A, alpha):
    """Google matrix (report, Q2 / Theorem 2).

    Parameters
    ----------
    A : array_like, shape (n, n)
    alpha : float, 0 < alpha < 1
        Damping factor.

    Returns
    -------
    S : ndarray, shape (n, n)   link matrix
    G : ndarray, shape (n, n)   G = alpha S + (1 - alpha)/n 1 1^T (all entries > 0)
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    S = my_link_matrix(A)
    n = S.shape[0]

    G = alpha * S + ((1 - alpha) / n) * np.ones((n, n))

    return S, G


# Equation: x_(k+1) = G*x_k
def my_pagerank_step(G, x):
    """One power-iteration step x_{k+1} = G x_k.

    G : ndarray (n, n);  x : ndarray (n,)  ->  ndarray (n,)
    """
    return G @ x


# Equation: x_(k+1) = G*x_k, stop when ||x_(k+1)-x_k||_1 < tol
def my_power_iteration(G, tol=1e-13, max_iter=100000):
    """Power iteration from the uniform vector x_0 = (1/n) 1.

    Parameters
    ----------
    G : array_like, shape (n, n)
    tol : float
        Stop when ||x_{k+1} - x_k||_1 < tol.
    max_iter : int

    Returns
    -------
    x : ndarray, shape (n,)
        Approximate PageRank vector (sums to 1).
    steps : ndarray, shape (k,)
        steps[k] = ||x_{k+1} - x_k||_1; len(steps) is the iteration count.

    Raises
    ------
    RuntimeError if the tolerance is not reached within max_iter steps.
    """
    G = np.asarray(G, dtype=float)

    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("G must be square.")

    n = G.shape[0]
    x = np.ones(n) / n
    steps = []

    for _ in range(max_iter):
        x_new = my_pagerank_step(G, x)
        difference = np.sum(np.abs(x_new - x))

        steps.append(difference)
        x = x_new

        if difference < tol:
            return x, np.array(steps)

    raise RuntimeError("Power iteration did not converge.")


# Equation: Mx = b
def my_gauss_solve(M, b):
    """Solve M x = b by Gaussian elimination with partial pivoting.

    Used for (I - alpha S) x = (1 - alpha)/n 1 (report, Q2). Partial pivoting
    is kept for safety, although I - alpha S is column diagonally dominant and
    needs no row exchanges.

    Parameters
    ----------
    M : array_like, shape (n, n)
    b : array_like, shape (n,)

    Returns
    -------
    x : ndarray, shape (n,)

    Raises
    ------
    ValueError if a pivot is smaller than 1e-14 (singular or nearly singular M).
    """
    M = np.array(M, dtype=float, copy=True)
    b = np.array(b, dtype=float, copy=True)

    n = len(b)

    if M.shape != (n, n):
        raise ValueError("M must be square and match b.")

    for k in range(n):
        pivot_row = k + np.argmax(np.abs(M[k:, k]))

        if abs(M[pivot_row, k]) < 1e-14:
            raise ValueError("Matrix is singular or nearly singular.")

        if pivot_row != k:
            M[[k, pivot_row]] = M[[pivot_row, k]]
            b[[k, pivot_row]] = b[[pivot_row, k]]

        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]
            b[i] -= factor * b[k]

    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (
            b[i] - np.dot(M[i, i + 1:], x[i + 1:])
        ) / M[i, i]

    return x


# Equation: Gx = alpha*Sx + ((1-alpha)/n)*1
def my_pagerank_outlinks(out_links, alpha=0.85,
                         tol=1e-12, max_iter=100000):
    """PageRank from out-link lists, without forming A, S or G (Iteration 3).

    Uses  G x = alpha (A D^{-1} x + (1/n) sum_{dangling j} x_j 1) + (1-alpha)/n 1,
    looping over pages in Python. Kept as submitted in Iteration 3; see
    my_pagerank_edges for the vectorized version.

    Parameters
    ----------
    out_links : list of lists, length n
        out_links[j] = local indices (0..n-1) of the pages that page j links to.
    alpha, tol, max_iter : as in my_power_iteration.

    Returns
    -------
    x : ndarray, shape (n,);  steps : ndarray of ||x_{k+1} - x_k||_1.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    n = len(out_links)
    x = np.ones(n) / n
    steps = []

    dangling = np.array(
        [len(targets) == 0 for targets in out_links]
    )

    for _ in range(max_iter):
        link_contribution = np.zeros(n)

        for j, targets in enumerate(out_links):
            if len(targets) > 0:
                link_contribution[targets] += (
                    x[j] / len(targets)
                )

        dangling_mass = np.sum(x[dangling])

        x_new = alpha * (
            link_contribution + dangling_mass / n
        ) + (1 - alpha) / n

        difference = np.sum(np.abs(x_new - x))
        steps.append(difference)
        x = x_new

        if difference < tol:
            return x, np.array(steps)

    raise RuntimeError("Sparse PageRank did not converge.")


# Equation: edge list (src -> dst) from out-link lists
def my_outlinks_to_edges(out_links):
    """Convert out-link lists into edge arrays.

    Returns
    -------
    src, dst : ndarray of int, shape (m,)
        Edge e goes from page src[e] to page dst[e] (so A[dst[e], src[e]] = 1).
    """
    src = np.repeat(np.arange(len(out_links)),
                    [len(t) for t in out_links])
    dst = np.fromiter((t for targets in out_links for t in targets),
                      dtype=np.int64, count=len(src))
    return src, dst


# Equation: (Gx)_i = alpha*( sum_{e: dst_e = i} x_{src_e}/d_{src_e}
#                            + (1/n) sum_{dangling j} x_j ) + (1-alpha)/n
def my_pagerank_edges(src, dst, n, alpha=0.85, tol=1e-12, max_iter=100000):
    """Vectorized sparse PageRank (final project).

    Same update as my_pagerank_outlinks, but each step is three NumPy
    operations on the m edges (np.bincount does the sum over in-links), so a
    step costs O(m + n) with no Python loop over pages. Never forms A, S or G.

    Parameters
    ----------
    src, dst : ndarray of int, shape (m,)   edge e is src[e] -> dst[e]
    n : int                                 number of pages
    alpha, tol, max_iter : as in my_power_iteration.

    Returns
    -------
    x : ndarray, shape (n,);  steps : ndarray of ||x_{k+1} - x_k||_1.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    if src.shape != dst.shape:
        raise ValueError("src and dst must have the same length.")
    if src.size and (min(src.min(), dst.min()) < 0
                     or max(src.max(), dst.max()) >= n):
        raise ValueError("edge endpoints must be local indices 0..n-1.")

    d = np.bincount(src, minlength=n).astype(float)   # out-degrees d_j
    dangling = d == 0
    inv_d = np.zeros(n)
    inv_d[~dangling] = 1.0 / d[~dangling]             # D^{-1}, 0 for dangling
    w = inv_d[src]                                    # 1/d_j on each edge

    x = np.ones(n) / n
    steps = []
    for _ in range(max_iter):
        link = np.bincount(dst, weights=x[src] * w, minlength=n)   # A D^{-1} x
        x_new = alpha * (link + x[dangling].sum() / n) + (1 - alpha) / n
        difference = np.abs(x_new - x).sum()
        steps.append(difference)
        x = x_new
        if difference < tol:
            return x, np.array(steps)

    raise RuntimeError("Vectorized PageRank did not converge.")


# Equation: report max|mine-ref| and ||mine-ref||/||ref||
def my_report(name, mine, ref):
    """Print max |mine - ref| and the relative 2-norm error ||mine-ref||/||ref||."""
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)

    abs_err = np.max(np.abs(mine - ref))
    denominator = np.linalg.norm(ref)

    if denominator == 0:
        rel_err = np.linalg.norm(mine - ref)
    else:
        rel_err = np.linalg.norm(mine - ref) / denominator

    print(
        f"{name:32s} "
        f"max|diff| = {abs_err:.2e} "
        f"rel = {rel_err:.2e}"
    )


# Short alias for compatibility with the worked example.
report = my_report
