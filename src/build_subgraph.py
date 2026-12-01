"""Build the 3,000-page web-Stanford subgraph used in the report.

Owner: Krishnananda Das.  Checked by: Krisha Patel.
Run from anywhere (after src/download_data.py):  python src/build_subgraph.py
Options:  --input FILE  --output FILE  --n PAGES  (defaults come from config.py)

Rule (Iteration 2, Section 8): start at the page with the most in-links and
follow out-links breadth-first, in order of node ID, until 3,000 pages are
collected; keep every edge whose two endpoints are both selected. The rule is
deterministic (no random numbers), and the page selection is the same code as
`explore_snap.py --rule bfs`, so both scripts give the same subgraph.

Writes data/bfs_subgraph.npz with
    nodes      int64, shape (n,)   original SNAP page IDs, sorted
    out_links  object, shape (n,)  out_links[j] = sorted SNAP IDs that page nodes[j] links to
(the format read by data_io.load_subgraph and run_real.py). Prints the size of
the result: n pages, m edges, number of dangling pages.
"""
import argparse
import sys

import numpy as np

from config import RAW_SNAP_FILE, SUBGRAPH_FILE, SUBGRAPH_SIZE
from explore_snap import load_edges, select_nodes

# Values reported in Table 3 of the Iteration 2 report for the default 3,000-page crawl.
REPORTED = {"n": 3000, "m": 32667, "dangling": 251}


def build_subgraph(df, n_keep):
    """Select n_keep pages by breadth-first crawl and return (nodes, out_links).

    df      DataFrame with integer columns 'from' and 'to' (one row per hyperlink)
    n_keep  number of pages to keep
    nodes     int64 array of the kept SNAP page IDs, sorted
    out_links object array; out_links[j] is the sorted list of kept pages that nodes[j] links to
    """
    all_nodes = np.union1d(df["from"].to_numpy(), df["to"].to_numpy())
    keep = np.sort(select_nodes(df, all_nodes, n_keep, "bfs")).astype(np.int64)

    inside = df["from"].isin(keep) & df["to"].isin(keep)
    edges = df[inside].drop_duplicates().sort_values(["from", "to"])

    out_links = np.empty(len(keep), dtype=object)
    for j in range(len(keep)):
        out_links[j] = []
    sources = edges["from"].to_numpy()
    targets = edges["to"].to_numpy()
    rows = np.searchsorted(keep, sources)
    for row, target in zip(rows, targets):          # edges are sorted, so each list stays sorted
        out_links[row].append(int(target))
    return keep, out_links


def check(nodes, out_links):
    """Sanity checks on the result; raises AssertionError if one fails."""
    members = set(int(v) for v in nodes)
    assert (np.diff(nodes) > 0).all(), "nodes must be sorted and unique"
    for links in out_links:
        assert all(t in members for t in links), "an edge points outside the subgraph"
        assert all(a < b for a, b in zip(links, links[1:])), "out-links must be sorted and unique"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", default=RAW_SNAP_FILE, help="web-Stanford.txt.gz")
    parser.add_argument("--output", default=SUBGRAPH_FILE, help="where to write the .npz file")
    parser.add_argument("--n", type=int, default=SUBGRAPH_SIZE, help="number of pages to keep")
    args = parser.parse_args()

    try:
        df = load_edges(args.input)
    except FileNotFoundError:
        sys.exit(f"{args.input} not found. Run  python src/download_data.py  first.")
    nodes, out_links = build_subgraph(df, args.n)
    check(nodes, out_links)

    n = len(nodes)
    m = sum(len(links) for links in out_links)
    dangling = sum(len(links) == 0 for links in out_links)
    np.savez(args.output, nodes=nodes, out_links=out_links)
    print(f"n = {n}, m = {m}, dangling = {dangling}")
    print(f"Saved {args.output}")

    if args.n == REPORTED["n"] and (m, dangling) != (REPORTED["m"], REPORTED["dangling"]):
        print(f"WARNING: the report states m = {REPORTED['m']}, dangling = {REPORTED['dangling']}; "
              "check that the input is the original web-Stanford.txt.gz.")


if __name__ == "__main__":
    main()
