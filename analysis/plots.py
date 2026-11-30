import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tables import NAMES, read, source_line


def interval_errors(rows):
    """Matplotlib wants distances from the estimate, not the bounds"""
    estimates = [float(row["estimate"]) for row in rows]
    below = [e - float(row["lower"]) for e, row in zip(estimates, rows)]
    above = [float(row["upper"]) - e for e, row in zip(estimates, rows)]
    return estimates, [below, above]


def save(fig, header, path):
    fig.text(0.01, 0.01, source_line(header), fontsize=6, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: .venv/bin/python analysis/plots.py <results_dir>")
    results = Path(sys.argv[1])
    header, rows = read(results / "bootstrap.csv")
    q = {row["quantity"]: row for row in rows}

    fig, ax = plt.subplots(figsize=(6, 4))
    medians = [q["median_" + c] for c in NAMES]
    estimates, errors = interval_errors(medians)
    ax.errorbar(list(NAMES.values()), estimates, yerr=errors, fmt="o", capsize=4)
    ax.set_ylabel("Median time per gradient (µs)")
    ax.set_title("Figure 1. Median time per gradient, with 95% intervals")
    save(fig, header, results / "figure1.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["S graph reuse", "S tape reuse", "I (interaction)"]
    estimates, errors = interval_errors([q["s_graph_reuse"], q["s_tape_reuse"], q["interaction"]])
    ax.errorbar(labels, estimates, yerr=errors, fmt="o", capsize=4)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_ylabel("Ratio of medians")
    ax.set_title("Figure 2. Reuse speedups and I, with 95% intervals")
    save(fig, header, results / "figure2.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    representations = ["Graph", "Tape"]
    execution = [float(q["median_graph_reused"]["estimate"]), float(q["median_tape_reused"]["estimate"])]
    recording = [float(q["recording_cost_graph"]["estimate"]), float(q["recording_cost_tape"]["estimate"])]
    ax.bar(representations, execution, label="Execution (reused median)")
    ax.bar(representations, recording, bottom=execution, label="Recording (rebuilt minus reused median)")
    ax.set_ylabel("Time per gradient (µs)")
    ax.set_title("Figure 3. Time per gradient split into recording and execution")
    ax.set_ylim(0, 1.3 * max(e + r for e, r in zip(execution, recording)))
    ax.legend(loc="upper right")
    save(fig, header, results / "figure3.png")
    print(f"wrote figure1.png, figure2.png and figure3.png to {results}")


if __name__ == "__main__":
    main()
