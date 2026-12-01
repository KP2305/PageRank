"""Unit tests for src/simulate.py (the webs, the exact truth, the random surfer)."""
import numpy as np

from simulate import (adjacency_from_links, four_page_adjacency, simulate_surfer,
                      six_page_adjacency, six_page_truth)


def test_four_page_adjacency_matches_the_report():
    expected = [[0, 0, 1, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0]]
    assert np.array_equal(four_page_adjacency(), expected)


def test_six_page_adjacency_has_one_dangling_page():
    A = six_page_adjacency()
    assert A.shape == (6, 6) and set(np.unique(A)) == {0.0, 1.0}
    assert list(A.sum(axis=0)) == [2, 1, 2, 1, 2, 0]            # page 5 has no out-links


def test_adjacency_from_links_uses_the_column_convention():
    A = adjacency_from_links({0: [1], 1: [], 2: [0, 1]})
    assert A[1, 0] == 1 and A[0, 2] == 1 and A[1, 2] == 1 and A.sum() == 3


def test_six_page_truth_is_a_probability_vector_and_matches_the_report():
    x = six_page_truth(0.85)
    assert np.isclose(x.sum(), 1.0) and (x > 0).all()
    assert np.allclose(x, [0.211447, 0.118991, 0.220133, 0.211447, 0.208856, 0.029126], atol=1e-6)


def test_surfer_is_reproducible_for_a_fixed_seed():
    _, f1, _ = simulate_surfer(2000, seed=0)
    _, f2, _ = simulate_surfer(2000, seed=0)
    assert np.array_equal(f1, f2) and np.isclose(f1.sum(), 1.0)


def test_surfer_error_shrinks_with_more_steps():
    errors = []
    for n_steps in (1_000, 100_000):
        _, freq, truth = simulate_surfer(n_steps, seed=0)
        errors.append(np.abs(freq - truth).sum())
    assert errors[1] < errors[0]
    assert np.isclose(errors[0], 0.04198211, atol=1e-8)          # value in the report
