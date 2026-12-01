"""Unit tests for src/methods.py (the from-scratch PageRank functions).

Each test compares a function with a value worked out by hand in the report
(four-page example, six-page example) or with an independent computation.
Run from the repository root:  python -m pytest -q
"""
import numpy as np
import pytest

import methods
from methods import (my_gauss_solve, my_google_matrix, my_link_matrix,
                     my_out_degrees, my_outlinks_to_edges, my_pagerank_edges,
                     my_pagerank_outlinks, my_pagerank_step, my_power_iteration,
                     my_report)

# Four-page web of the worked example: 0->{1,2}, 1->{2,3}, 2->{0}, 3 dangling.
A4 = np.array([[0, 0, 1, 0],
               [1, 0, 0, 0],
               [1, 1, 0, 0],
               [0, 1, 0, 0]], dtype=float)
X4 = np.array([70760, 45600, 64980, 34907]) / 216247          # exact PageRank, alpha = 0.85

# Six-page web of Iteration 2 (page 5 dangling) and its PageRank (report, Table 4).
A6 = np.array([[0, 0, 1, 0, 1, 0],
               [1, 0, 0, 0, 0, 0],
               [1, 1, 0, 0, 0, 0],
               [0, 0, 1, 0, 1, 0],
               [0, 0, 0, 1, 0, 0],
               [0, 0, 0, 0, 0, 0]], dtype=float)
X6 = np.array([0.211447, 0.118991, 0.220133, 0.211447, 0.208856, 0.029126])


def random_web(n, seed, density=0.08, n_dangling=3):
    """Random 0/1 adjacency matrix with a few dangling pages (for cross-checks)."""
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < density).astype(float)
    np.fill_diagonal(A, 0)
    A[:, rng.choice(n, n_dangling, replace=False)] = 0
    return A


# ------------------------------------------------------------ out-degrees and S
def test_out_degrees_four_page():
    assert np.array_equal(my_out_degrees(A4), [2, 2, 1, 0])


@pytest.mark.parametrize("function", [my_out_degrees, my_link_matrix])
def test_non_square_matrix_is_rejected(function):
    with pytest.raises(ValueError):
        function(np.ones((2, 3)))


def test_link_matrix_matches_report():
    S = my_link_matrix(A4)
    expected = np.array([[0, 0, 1, 0.25],
                         [0.5, 0, 0, 0.25],
                         [0.5, 0.5, 0, 0.25],
                         [0, 0.5, 0, 0.25]])
    assert np.allclose(S, expected)


@pytest.mark.parametrize("A", [A4, A6, random_web(30, 1)])
def test_link_matrix_is_column_stochastic(A):
    """Iteration 2, Theorem 1: S >= 0 and every column sums to 1."""
    S = my_link_matrix(A)
    assert (S >= 0).all()
    assert np.allclose(S.sum(axis=0), 1.0, atol=1e-12)


def test_dangling_column_is_uniform():
    S = my_link_matrix(A6)
    assert np.allclose(S[:, 5], 1 / 6)


# ------------------------------------------------------------------ Google matrix
def test_google_matrix_entries_four_page():
    _, G = my_google_matrix(A4, 0.85)
    assert set(np.round(np.unique(G), 6)) == {0.0375, 0.25, 0.4625, 0.8875}
    assert np.isclose(G[0, 2], 71 / 80)


@pytest.mark.parametrize("A", [A4, A6, random_web(30, 2)])
def test_google_matrix_positive_and_column_stochastic(A):
    """Iteration 2, Theorem 2: G >= (1 - alpha)/n > 0 and columns sum to 1."""
    _, G = my_google_matrix(A, 0.85)
    assert (G >= 0.15 / A.shape[0] - 1e-15).all()
    assert np.allclose(G.sum(axis=0), 1.0, atol=1e-12)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.5])
def test_google_matrix_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        my_google_matrix(A4, alpha)


# ----------------------------------------------------------------- power iteration
def test_pagerank_step_keeps_a_probability_vector():
    """Iteration 2, Q5: G x is again a probability vector."""
    _, G = my_google_matrix(A6, 0.85)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.random(6)
        x /= x.sum()
        y = my_pagerank_step(G, x)
        assert (y >= 0).all() and np.isclose(y.sum(), 1.0, atol=1e-12)


def test_power_iteration_six_page_matches_report():
    _, G = my_google_matrix(A6, 0.85)
    x, steps = my_power_iteration(G, tol=1e-10)
    assert np.allclose(x, X6, atol=1e-6)
    assert len(steps) == 31                      # 31 iterations, as in the Iteration 2 report
    assert steps[-1] < 1e-10 and np.isclose(x.sum(), 1.0, atol=1e-12)


def test_power_iteration_four_page_matches_exact_answer():
    _, G = my_google_matrix(A4, 0.85)
    x, steps = my_power_iteration(G, tol=1e-13)
    assert np.allclose(x, X4, atol=1e-12)
    assert len(steps) == 40                      # Section "Second-way check"


def test_power_iteration_errors_shrink_geometrically():
    _, G = my_google_matrix(A6, 0.85)
    _, steps = my_power_iteration(G, tol=1e-12)
    assert (steps[1:] <= 0.85 * steps[:-1] + 1e-15).all()     # contraction factor <= alpha


def test_power_iteration_raises_when_it_cannot_converge():
    _, G = my_google_matrix(A6, 0.85)
    with pytest.raises(RuntimeError):
        my_power_iteration(G, tol=1e-13, max_iter=3)


def test_power_iteration_needs_more_steps_for_larger_alpha():
    steps = {a: len(my_power_iteration(my_google_matrix(random_web(40, 3), a)[1], tol=1e-12)[1])
             for a in (0.5, 0.85, 0.99)}
    assert steps[0.5] < steps[0.85] < steps[0.99]


# ------------------------------------------------------------ Gaussian elimination
def test_gauss_solve_matches_numpy_on_random_system():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(8, 8)) + 8 * np.eye(8)
    b = rng.normal(size=8)
    assert np.allclose(my_gauss_solve(M, b), np.linalg.solve(M, b), atol=1e-12)


def test_gauss_solve_pivots_when_the_leading_entry_is_zero():
    M = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(my_gauss_solve(M, [3.0, 5.0]), [5.0, 3.0])


def test_gauss_solve_does_not_change_its_inputs():
    M = np.array([[2.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    M0, b0 = M.copy(), b.copy()
    my_gauss_solve(M, b)
    assert np.array_equal(M, M0) and np.array_equal(b, b0)


def test_gauss_solve_rejects_singular_and_mismatched_systems():
    with pytest.raises(ValueError):
        my_gauss_solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        my_gauss_solve(np.eye(3), np.ones(2))


def test_gauss_solve_gives_the_exact_pagerank_of_the_four_page_web():
    """Q2: (I - alpha S) x = (1 - alpha)/n 1  has the solution (70760, ...)/216247."""
    S = my_link_matrix(A4)
    x = my_gauss_solve(np.eye(4) - 0.85 * S, np.full(4, 0.15 / 4))
    assert np.allclose(x, X4, atol=1e-14)
    assert np.isclose(x.sum(), 1.0)


# ------------------------------------------------------- sparse / vectorized versions
def links_from_matrix(A):
    return [list(np.flatnonzero(A[:, j])) for j in range(A.shape[1])]


@pytest.mark.parametrize("seed", [4, 5])
def test_sparse_versions_agree_with_the_dense_computation(seed):
    A = random_web(60, seed)
    _, G = my_google_matrix(A, 0.85)
    dense, _ = my_power_iteration(G, tol=1e-13)
    out_links = links_from_matrix(A)
    from_lists, _ = my_pagerank_outlinks(out_links, 0.85, tol=1e-13)
    src, dst = my_outlinks_to_edges(out_links)
    from_edges, _ = my_pagerank_edges(src, dst, 60, 0.85, tol=1e-13)
    assert np.allclose(from_lists, dense, atol=1e-12)
    assert np.allclose(from_edges, dense, atol=1e-12)
    assert np.isclose(from_edges.sum(), 1.0, atol=1e-12)


def test_outlinks_to_edges_round_trip():
    src, dst = my_outlinks_to_edges([[1, 2], [2, 3], [0], []])
    assert list(src) == [0, 0, 1, 1, 2] and list(dst) == [1, 2, 2, 3, 0]


def test_edges_version_handles_a_web_without_links():
    x, _ = my_pagerank_edges([], [], 5, 0.85)
    assert np.allclose(x, 0.2)                          # everything dangling: uniform


def test_edges_version_validates_its_input():
    with pytest.raises(ValueError):
        my_pagerank_edges([0], [1], 3, alpha=1.0)
    with pytest.raises(ValueError):
        my_pagerank_edges([0, 1], [1], 3)
    with pytest.raises(ValueError):
        my_pagerank_edges([0], [7], 3)


def test_outlinks_version_rejects_bad_alpha():
    with pytest.raises(ValueError):
        my_pagerank_outlinks([[1], [0]], alpha=0)


# ------------------------------------------------------------------------ report
def test_report_prints_max_difference_and_relative_error(capsys):
    my_report("demo", [1.0, 2.0], [1.0, 2.5])
    out = capsys.readouterr().out
    assert out.startswith("demo") and "5.00e-01" in out and "rel =" in out


def test_report_alias_and_zero_reference():
    assert methods.report is my_report
    my_report("zero reference", [0.0], [0.0])            # must not divide by zero
