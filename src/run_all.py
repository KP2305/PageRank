"""Reproduce every number and figure of the final report with one command.

Run from the repository root:  python src/run_all.py

Runs each script in order, prints its output and saves it to
results/<script>.txt, so the numbers in the report can be checked against a
fresh run. Needs only the committed data/bfs_subgraph.npz (no download).
"""
import subprocess
import sys

from config import RESULTS_DIR, ROOT

SCRIPTS = [
    "small_example.py",          # four-page worked example (Q1, Q2, Q4)
    "check_assumptions_sim.py",  # eight assumption checks, six-page web
    "check_simulation.py",       # six-page truth, eig, alpha = 0.99 stress test
    "run_real.py",               # 3,000-page subgraph PageRank
    "scipy_check.py",            # library comparison on the real data
    "baseline_indegree.py",      # baseline: in-degree ranking
    "sensitivity_alpha.py",      # alpha sweep on the real data
    "final_questions.py",        # required questions Q2-Q5 experiments
    "make_figures.py",           # Q3, Monte Carlo and real-data convergence figures
]


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    failed = []
    for name in SCRIPTS:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        run = subprocess.run([sys.executable, str(ROOT / "src" / name)],
                             cwd=ROOT, capture_output=True, text=True)
        print(run.stdout, end="")
        (RESULTS_DIR / name.replace(".py", ".txt")).write_text(run.stdout)
        if run.returncode != 0:
            print(run.stderr)
            failed.append(name)
    print(f"\n{len(SCRIPTS) - len(failed)} of {len(SCRIPTS)} scripts ran without errors.")
    if failed:
        print("Failed:", ", ".join(failed))
        sys.exit(1)
    print("Outputs saved in results/, figures in figures/.")


if __name__ == "__main__":
    main()
