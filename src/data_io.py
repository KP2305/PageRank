"""Load the saved 3,000-page web-Stanford subgraph.

Owner: Krisha Patel.  Checked by: Krishnananda Das.

data/bfs_subgraph.npz holds two arrays (written by build_subgraph.py):
    nodes      int64, shape (n,)  original SNAP page IDs, sorted
    out_links  object, shape (n,) out_links[j] = SNAP IDs that page nodes[j] links to
The solvers expect *local* indices 0..n-1, so the SNAP IDs are mapped here once.
"""
import numpy as np

from config import SUBGRAPH_FILE


def load_subgraph(path=SUBGRAPH_FILE):
    """Return (nodes, out_links) with out_links in local indices 0..n-1.

    Raises FileNotFoundError with instructions if the file is missing, and
    AssertionError if an edge points outside the subgraph.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run  python src/download_data.py  and then "
            "python src/build_subgraph.py  (see README).")
    data = np.load(path, allow_pickle=True)
    nodes = data["nodes"]
    out_ids = data["out_links"]

    node_to_index = {int(node): i for i, node in enumerate(nodes)}
    assert all(int(t) in node_to_index for links in out_ids for t in links), \
        "Some destinations are outside the extracted subgraph."
    out_links = [[node_to_index[int(t)] for t in out_ids[i]]
                 for i in range(len(nodes))]
    return nodes, out_links
