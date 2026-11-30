import csv
import sys
from pathlib import Path

NAMES = {"graph": "Graph", "graph_reused": "Graph reused", "tape": "Tape", "tape_reused": "Tape reused"}
# differ between files from the same run, so they are left out of the comparison
PER_FILE_KEYS = {"utc_time", "input", "bootstrap_replicates", "bootstrap_seed", "interval", "verdict", "units"}


def read(path):
    """Returns the '# key: value' header as a dict and the data rows as dicts."""
    header, lines = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("# "):
                key, value = line[2:].rstrip("\n").split(": ", 1)
                header[key] = value
            else:
                lines.append(line)
    return header, list(csv.DictReader(lines))


def check_same_run(headers):
    """Stops if the files disagree on any shared key, so no table mixes two runs."""
    first_name, first = next(iter(headers.items()))
    for name, header in headers.items():
        for key in first.keys() & header.keys() - PER_FILE_KEYS:
            if header[key] != first[key]:
                sys.exit(f"{name} and {first_name} disagree on {key}: {header[key]!r} vs {first[key]!r}")


def source_line(header):
    dirty = " (uncommitted changes)" if header["git_dirty"] == "yes" else ""
    return (f"Source: {header['machine']}, {header['os']}, {header['compiler']}, flags `{header['flags']}`, "
            f"n = {header['n']}, d = {header['d']}, R = {header['repetitions']}, "
            f"commit {header['git_commit'][:10]}{dirty}.")


def table_2(header, rows):
    lines = ["**Table 2.** Memory and recorded operations per gradient evaluation.", "",
             "| Condition | Allocations | Peak bytes | Retained bytes | Recorded operations |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {NAMES[row['condition']]} | {row['allocs']} | {row['peak_bytes']} | "
                     f"{row['retained_bytes']} | {row['ops']} |")
    lines += ["",
              "Allocations and peak bytes are for one warm call; peak bytes are the bytes requested "
              "above the level before the call, excluding allocator overhead. Retained bytes are held "
              "by the recording between calls. Recorded operations include the 3 inputs (β, y and the "
              "prior constant).", "", source_line(header)]
    return "\n".join(lines) + "\n"


def table_3(header, rows):
    quantity = {row["quantity"]: row for row in rows}

    def evidence(name, label):
        row = quantity[name]
        return f"{label} = {float(row['estimate']):.4f} [{float(row['lower']):.4f}, {float(row['upper']):.4f}]"

    hypotheses = [
        ("H1 (reuse): reusing a recording is faster than rebuilding it, for both representations",
         quantity["s_graph_reuse"]["verdict"],
         evidence("s_graph_reuse", "S graph reuse") + "; " + evidence("s_tape_reuse", "S tape reuse")),
        ("**H2 (interaction, main): reuse saves more time for the graph than for the tape**",
         quantity["interaction"]["verdict"], evidence("interaction", "I")),
        ("H3 (layout): with both reused, the tape is faster than the graph",
         quantity["s_tape_over_graph"]["verdict"], evidence("s_tape_over_graph", "S tape/graph")),
    ]
    lines = ["**Table 3.** Hypotheses and outcomes.", "",
             "| Hypothesis | Outcome | Evidence: estimate [95% interval] |", "| --- | --- | --- |"]
    for statement, outcome, shown in hypotheses:
        lines.append(f"| {statement} | {outcome} | {shown} |")
    lines += ["",
              f"A hypothesis is supported if its 95% percentile bootstrap interval ({header['bootstrap_replicates']} "
              "replicates) lies entirely above 1. H1 needs both reuse speedups. Speedups are ratios of median "
              "times per call: above 1 means reuse is faster (H1), reuse saves more for the graph (H2) "
              "or the tape is faster (H3).", "", source_line(header)]
    return "\n".join(lines) + "\n"


def error_text(value):
    return "0" if value == 0.0 else f"{value:.1e}"


def table_1(header, rows, timing_rows):
    lines = ["**Table 1.** Verification: maximum relative error of each gradient.", "",
             "| Check | Compared | Max relative error | Tolerance | Passed |", "| --- | --- | ---: | ---: | --- |"]
    for row in rows:
        lines.append(f"| {row['check']} | {row['conditions'].replace('_', ' ')} | "
                     f"{error_text(float(row['error']))} | {float(row['tolerance']):.0e} | {row['passed']} |")
    for condition, name in NAMES.items():
        largest = max(float(row["max_error"]) for row in timing_rows if row["condition"] == condition)
        lines.append(f"| every timed batch | {name.lower()} vs tape rebuilt at β₀ | {error_text(largest)} | 1e-12 | {'yes' if largest <= 1e-12 else 'no'} |")
    lines += ["",
              "Errors are relative to the largest component of the reference gradient, at β₀. The timed-batch rows "
              "give the largest error over all R batches of each condition; the benchmark refuses timings above 1e-12.",
              "", source_line(header)]
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis/tables.py <raw_dir> <results_dir>")
    raw, results = Path(sys.argv[1]), Path(sys.argv[2])
    memory_header, memory_rows = read(raw / "memory.csv")
    timing_header, timing_rows = read(raw / "timing.csv")
    verification_header, verification_rows = read(raw / "verification.csv")
    bootstrap_header, bootstrap_rows = read(results / "bootstrap.csv")
    check_same_run({"memory.csv": memory_header, "timing.csv": timing_header,
                    "verification.csv": verification_header, "bootstrap.csv": bootstrap_header})
    (results / "table1.md").write_text(table_1(verification_header, verification_rows, timing_rows))
    (results / "table2.md").write_text(table_2(memory_header, memory_rows))
    (results / "table3.md").write_text(table_3(bootstrap_header, bootstrap_rows))
    print(f"wrote table1.md, table2.md and table3.md to {results}")


if __name__ == "__main__":
    main()
