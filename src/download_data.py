"""Download the SNAP web-Stanford edge list into data/ (not committed to Git).

Owner: Krishnananda Das.  Checked by: Krisha Patel.
Run from anywhere:  python src/download_data.py
Options:  --force  download again even if a valid file is already there
          --url U  use another address (for example a mirror or a local file:// URL)

The file is saved as data/web-Stanford.txt.gz (do not unzip it). It is checked
after the download: it must be a complete gzip file with exactly 2,312,497
edge lines, as in Table 2 of the Iteration 2 report.
"""
import argparse
import gzip
import sys
import urllib.request

from config import DATA_DIR, RAW_SNAP_FILE, SNAP_URL

EXPECTED_EDGES = 2_312_497      # lines that are not '#' comments (Iteration 2, Table 2)


def count_edges(path):
    """Return the number of edge lines in a gzip edge list (reads the whole file,
    so a truncated or corrupt download raises an error here)."""
    edges = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                edges += 1
    return edges


def is_valid(path):
    """True if `path` exists, is a complete gzip file and has the expected edge count."""
    if not path.exists():
        return False
    try:
        return count_edges(path) == EXPECTED_EDGES
    except (OSError, EOFError):
        return False


def download(url, dest):
    """Download `url` to `dest`. The file is saved under a temporary name and only
    moved to `dest` after it has been checked, so a failed or wrong download never
    replaces a good data file. Raises OSError, EOFError or ValueError on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (DS5020 PageRank project)"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
        edges = count_edges(tmp)                      # also fails on a truncated gzip file
        if edges != EXPECTED_EDGES:
            raise ValueError(f"expected {EXPECTED_EDGES:,} edges but found {edges:,}: "
                             "this is not web-Stanford")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    size_mb = tmp.stat().st_size / 1e6
    tmp.replace(dest)
    return size_mb, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="download even if a valid file exists")
    parser.add_argument("--url", default=SNAP_URL, help="address to download from")
    args = parser.parse_args()

    if is_valid(RAW_SNAP_FILE) and not args.force:
        print(f"{RAW_SNAP_FILE} already exists and is valid "
              f"({EXPECTED_EDGES:,} edges). Nothing to do (use --force to download again).")
        return

    print(f"Downloading {args.url}\n  -> {RAW_SNAP_FILE}")
    try:
        size_mb, edges = download(args.url, RAW_SNAP_FILE)
    except (OSError, EOFError, ValueError) as error:
        sys.exit(f"Download failed: {error}\n"
                 "Download web-Stanford.txt.gz by hand from "
                 f"https://snap.stanford.edu/data/web-Stanford.html and put it in {DATA_DIR}")
    print(f"Downloaded {size_mb:.1f} MB, {edges:,} edges.")
    print("OK: the file matches the dataset described in the report.")


if __name__ == "__main__":
    main()
