"""Export benchmark summaries and SVG/PNG figures without running any workloads.

Usage: python benchmarks/summarize_performance.py RUN_DIR [RUN_DIR ...] --output OUT_DIR
Requires matplotlib, available through the project's examples extra. Only summarize
finished runs: each input must contain metadata.json, results.jsonl and parity.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Row = dict[str, Any]
METRICS = {
    "import_s": "import_s",
    "build_s": "build_s",
    "cold_step_s": "cold_step_s",
    "warm_step_ms": "step_ms_median",
    "import_rss_mib": "import_rss_mib",
    "warm_rss_mib": "warm_rss_mib",
    "peak_rss_mib": "peak_rss_mib",
    "supervisor_peak_rss_mib": "supervisor_peak_rss_mib",
    "initial_sat": "initial_sat",
    "final_sat": "final_sat",
    "units_per_second": "units_per_second",
    "train_s": "train_s",
    "process_wall_s": "process_wall_s",
    "graph_nodes": "graph_nodes",
}
PARITY_STAGES = ("initial", "gradient", "one_update", "final")
PARITY_RTOL, PARITY_ATOL = 3e-4, 3e-6
VARIANTS = {
    "previous_master_tf": ("Earlier master · TF", "#CC79A7", "s"),
    "previous_tf": ("Previous · TF", "#666666", "o"),
    "new_tf": ("New · TF", "#0072B2", "D"),
    "new_torch": ("New · Torch", "#D55E00", "^"),
}


def load_run(directory: Path) -> Row:
    """Read complete records without merging runs or discarding failed workers."""
    directory = directory.resolve()
    metadata = json.loads((directory / "metadata.json").read_text())
    parity_path = directory / "parity.json"
    if not parity_path.exists():
        raise ValueError(f"{directory} has no parity.json; wait for the benchmark to finish.")
    results = []
    identities = set()
    for line_number, line in enumerate((directory / "results.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        result = json.loads(line)
        identity = (result["case"]["id"], result["variant"], result["repeat"])
        if identity in identities:
            raise ValueError(f"Duplicate worker {identity} in {directory}, line {line_number}")
        identities.add(identity)
        results.append(result)
    return {
        "directory": str(directory),
        "metadata": metadata,
        "results": results,
        "parity": json.loads(parity_path.read_text()),
    }


def natural_key(value: str) -> list[tuple[int, Any]]:
    """Sort numbered workloads by their numeric sizes rather than lexicographically."""
    return [(0, int(part)) if part.isdigit() else (1, part) for part in re.split(r"(\d+)", value)]


def add_statistics(row: Row, name: str, values: list[float | None]) -> None:
    """Store process-level median and extrema, leaving unavailable metrics empty."""
    finite = [value for value in values if value is not None and math.isfinite(value)]
    row[f"{name}_median"] = statistics.median(finite) if finite else None
    row[f"{name}_min"] = min(finite) if finite else None
    row[f"{name}_max"] = max(finite) if finite else None


def satisfaction_parity(run: Row) -> list[Row]:
    """Compare scalar satisfaction for matched successful workers without modifying raw data."""
    reference = {
        (record["case"]["id"], record["repeat"]): record
        for record in run["results"]
        if record["variant"] == "previous_tf"
    }
    comparisons = []
    for candidate in run["results"]:
        if candidate["variant"] == "previous_tf":
            continue
        baseline = reference.get((candidate["case"]["id"], candidate["repeat"]))
        comparison = {
            "input_directory": run["directory"],
            "case": candidate["case"]["id"],
            "variant": candidate["variant"],
            "repeat": candidate["repeat"],
            "reference_variant": "previous_tf",
            "status": "unavailable",
            "reason": None,
            "checks": {},
        }
        if candidate["status"] != "ok":
            comparison["reason"] = f"Candidate status: {candidate['status']}"
        elif baseline is None:
            comparison["reason"] = "No matching baseline result"
        elif baseline["status"] != "ok":
            comparison["reason"] = f"Baseline status: {baseline['status']}"
        elif any(
            record.get(field) is None or not math.isfinite(record[field])
            for record in (baseline, candidate)
            for field in ("initial_sat", "final_sat")
        ):
            comparison["reason"] = "Missing or nonfinite satisfaction value"
        else:
            for field in ("initial_sat", "final_sat"):
                expected, actual = baseline[field], candidate[field]
                error = abs(expected - actual)
                comparison["checks"][field] = {
                    "reference": expected,
                    "candidate": actual,
                    "max_abs_error": error,
                    # Match numpy.allclose(reference, candidate) in performance.compare.
                    "passed": error <= PARITY_ATOL + PARITY_RTOL * abs(actual),
                }
            comparison["status"] = (
                "passed"
                if all(check["passed"] for check in comparison["checks"].values())
                else "failed"
            )
        comparisons.append(comparison)
    return comparisons


def add_satisfaction_parity(row: Row, comparisons: list[Row]) -> None:
    """Summarize scalar checks, preserving unavailable coverage instead of claiming a pass."""
    available = [item for item in comparisons if item["status"] != "unavailable"]
    is_reference = row["variant"] == "previous_tf"
    complete = len(available) == row["expected_reps"]
    row["satisfaction_parity_reps"] = len(available)
    row["satisfaction_parity_unavailable_reps"] = (
        0 if is_reference else max(0, row["expected_reps"] - len(available))
    )
    stages = []
    for field in ("initial_sat", "final_sat"):
        checks = [item["checks"][field] for item in available]
        passed = all(check["passed"] for check in checks) if checks else None
        if passed and not complete:
            passed = None
        row[f"satisfaction_parity_{field}_pass"] = passed
        row[f"satisfaction_parity_{field}_max_abs_error"] = max(
            (check["max_abs_error"] for check in checks), default=None
        )
        stages.append(passed)
    passed = None
    if False in stages:
        passed = False
    elif all(stage is True for stage in stages):
        passed = True
    row["satisfaction_parity_pass"] = passed
    status = "unavailable"
    if is_reference:
        status = "reference"
    elif passed is not None:
        status = "passed" if passed else "failed"
    row["satisfaction_parity_status"] = status


def summarize_run(run: Row) -> list[Row]:
    """Aggregate fresh-process repetitions within one source directory only."""
    groups = defaultdict(list)
    for result in run["results"]:
        case = result["case"]
        groups[case["id"], case.get("mode", "default"), result["variant"]].append(result)
    metadata = run["metadata"]
    variants = {variant["name"]: variant for variant in metadata["variants"]}
    scalar_parity = satisfaction_parity(run)
    summaries = []
    for (case_id, mode, variant), records in sorted(groups.items()):
        successful = [record for record in records if record["status"] == "ok"]
        cases = {json.dumps(record["case"], sort_keys=True) for record in records}
        if len(cases) != 1:
            raise ValueError(f"Inconsistent case definitions: {run['directory']}, {case_id}")
        case = records[0]["case"]
        parity = [
            item for item in run["parity"] if item["case"] == case_id and item["variant"] == variant
        ]
        checks = [check for item in parity for check in item["checks"].values()]
        passed = all(check["passed"] for check in checks) if checks else None
        parity_status = "missing"
        if variant == "previous_tf":
            parity_status = "reference"
        elif checks:
            parity_status = "failed" if not passed else "passed"
            if passed and len(parity) != len(successful):
                parity_status = "partial"
        row = {
            "dataset": Path(run["directory"]).name,
            "input_directory": run["directory"],
            "profile": metadata["profile"],
            "case": case_id,
            "kind": case["kind"],
            "mode": mode,
            "variant": variant,
            "backend": variants[variant]["backend"],
            "execution": ";".join(sorted({record["execution"] for record in successful})),
            "source_sha": variants[variant]["sha"],
            "framework_version": ";".join(
                sorted({record["framework_version"] for record in successful})
            ),
            "reps": len(successful),
            "attempts": len(records),
            "expected_reps": metadata["repeats"],
            "failed_runs": len(records) - len(successful),
            "missing_runs": max(0, metadata["repeats"] - len(records)),
            "status_counts": json.dumps(Counter(record["status"] for record in records)),
            "failure_stages": json.dumps(
                Counter(
                    record.get("last_stage", "unknown")
                    for record in records
                    if record["status"] != "ok"
                )
            ),
            "case_definition": json.dumps(case, sort_keys=True),
            "parity_reps": len(parity),
            "parity_status": parity_status,
            "parity_pass": passed,
            "parity_max_abs_error": max((check["max_abs_error"] for check in checks), default=None),
        }
        for name, field in METRICS.items():
            add_statistics(row, name, [record.get(field) for record in successful])
        add_statistics(
            row,
            "peak_above_import_mib",
            [record["peak_rss_mib"] - record["import_rss_mib"] for record in successful],
        )
        for stage in PARITY_STAGES:
            stage_checks = [item["checks"][stage] for item in parity if stage in item["checks"]]
            row[f"parity_{stage}_pass"] = (
                all(check["passed"] for check in stage_checks) if stage_checks else None
            )
            row[f"parity_{stage}_max_abs_error"] = max(
                (check["max_abs_error"] for check in stage_checks), default=None
            )
        add_satisfaction_parity(
            row,
            [
                item
                for item in scalar_parity
                if item["case"] == case_id and item["variant"] == variant
            ],
        )
        summaries.append(row)
    return summaries


def case_label(row: Row) -> str:
    """Describe a workload's domain size and rule count without implying equal work."""
    case = json.loads(row["case_definition"])
    size = f"{case['n']:,}"
    if case["kind"] == "kb_facts":
        return f"KB · {case['rules']:,} facts · n={size}"
    if case["kind"] == "typed":
        return f"Typed · {size} × {case['labels']:,}"
    if case["kind"] == "transitive":
        return f"Transitivity · n={size}"
    if case.get("diagonal"):
        return f"Diagonal pairs · n={size}"
    if "density" in case:
        return f"Masked pairs · n={size} · {case['density']:.0%}"
    return f"{'Neural' if case['kind'] == 'neural' else 'All pairs'} · n={size}"


def export_tables(runs: list[Row], rows: list[Row], output: Path) -> None:
    """Write CSV statistics and a lossless JSON bundle of source records and metadata."""
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    bundle = {
        "schema_version": 1,
        "summary_schema": {
            "grouping": "input directory, case, mode, variant; sources are never pooled",
            "reps": "successful fresh-process repetitions; failures are excluded from metrics",
            "metrics": METRICS,
            "statistics": "median/min/max across processes, not confidence intervals",
            "warm_step_ms": "median across each process's measured block times per step",
            "cold_step_s": "first training-path call after eager validation and optimizer setup",
            "peak_rss_mib": "full-worker high-water RSS, including eager validation",
            "peak_above_import_mib": "per-process peak_rss_mib minus import_rss_mib",
            "parity_reference": "previous_tf within the same source directory and repeat",
            "checkpoint_parity": "original parity.json checks full parameter and gradient arrays",
            "satisfaction_parity": {
                "rtol": PARITY_RTOL,
                "atol": PARITY_ATOL,
                "comparison": "abs(reference - candidate) <= atol + rtol * abs(candidate)",
                "coverage": "matching successful workers; missing or failed runs are unavailable",
                "pass": "true only when all expected repeats are available and pass",
            },
            "missing_values": "JSON null / empty CSV cell; never an invented zero or pass",
        },
        "sources": runs,
        "derived_satisfaction_parity": [item for run in runs for item in satisfaction_parity(run)],
        "summary": rows,
    }
    (output / "raw_results.json").write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")


def plot_panels(
    rows: list[Row],
    panels: list[tuple[str, str, float]],
    title: str,
    output: Path,
    logarithmic: bool,
    note: str,
) -> None:
    """Plot medians with between-process min/max bars, preserving missing/failed groups."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    cases = sorted({row["case"] for row in rows}, key=natural_key)
    variants = sorted(
        {row["variant"] for row in rows},
        key=lambda name: (list(VARIANTS).index(name) if name in VARIANTS else len(VARIANTS), name),
    )
    by_group = {(row["case"], row["variant"]): row for row in rows}
    failed_parity = {
        row["case"]
        for row in rows
        if row["parity_pass"] is False or row["satisfaction_parity_pass"] is False
    }
    labels = {
        row["case"]: case_label(row) + (" †" if row["case"] in failed_parity else "")
        for row in rows
    }
    height = max(4.4, len(cases) * 0.53 + 2.3)
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(8 + 4 * (len(panels) - 1), height),
        squeeze=False,
        sharey=True,
    )
    styles = {
        variant: VARIANTS.get(variant, (variant, f"C{index}", "o"))
        for index, variant in enumerate(variants)
    }
    for axis, (metric, label, factor) in zip(axes[0], panels, strict=True):
        if logarithmic:
            axis.set_xscale("log")
        else:
            axis.set_xlim(left=0)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
        for spine in ("top", "right", "left"):
            axis.spines[spine].set_visible(False)
        for position, case in enumerate(cases):
            if position % 2 == 0:
                axis.axhspan(position - 0.46, position + 0.46, color="#f4f6f8", zorder=0)
            for index, variant in enumerate(variants):
                row = by_group.get((case, variant))
                y = position + (index - (len(variants) - 1) / 2) * 0.17
                _, color, marker = styles[variant]
                if row is None or row[f"{metric}_median"] is None:
                    status = (
                        "not run" if row is None else "/".join(json.loads(row["status_counts"]))
                    )
                    axis.text(
                        0.02,
                        y,
                        status,
                        transform=axis.get_yaxis_transform(),
                        color=color,
                        fontsize=7,
                        va="center",
                    )
                    continue
                center = row[f"{metric}_median"] * factor
                low, high = row[f"{metric}_min"] * factor, row[f"{metric}_max"] * factor
                if logarithmic and low <= 0:
                    raise ValueError(f"Nonpositive log-scale metric: {case}, {variant}, {metric}")
                error = [[center - low], [high - center]] if row["reps"] > 1 else None
                axis.errorbar(
                    center,
                    y,
                    xerr=error,
                    fmt=marker,
                    color=color,
                    markersize=5.5,
                    capsize=2.5,
                    linewidth=1.1,
                    zorder=3,
                )
        axis.set_xlabel(label)
        axis.set_yticks(list(range(len(cases))), [labels[case] for case in cases])
        axis.tick_params(axis="y", length=0, labelsize=9)
        axis.set_ylim(len(cases) - 0.5, -0.5)
    # Matching units in multi-panel charts use matching limits for direct comparison.
    if len(panels) > 1:
        limits = [axis.get_xlim() for axis in axes[0]]
        for axis in axes[0]:
            axis.set_xlim(min(low for low, _ in limits), max(high for _, high in limits))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1 - 0.08 / height)
    handles = [
        Line2D(
            [],
            [],
            color=styles[name][1],
            marker=styles[name][2],
            linestyle="none",
            label=styles[name][0],
            markersize=6,
        )
        for name in variants
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.62, 1 - 0.6 / height),
        ncol=min(4, len(handles)),
        frameon=False,
        fontsize=9,
    )
    single = all(row["expected_reps"] == 1 for row in rows)
    repetitions = (
        "Single process per group: no variability estimate."
        if single
        else "Dots: process medians; bars: process min–max, not confidence intervals."
    )
    if not single and any(row["reps"] == 1 for row in rows):
        repetitions += " Groups with n=1 have no error bars."
    if not single:
        counts = ", ".join(str(count) for count in sorted({row["reps"] for row in rows}))
        repetitions += f" Successful processes per group: n={counts}."
    if any(row["failed_runs"] or row["missing_runs"] for row in rows):
        repetitions += " Some runs failed or are missing; see CSV."
    width = 100 if len(panels) == 1 else 155
    footer = textwrap.fill(repetitions, width=width) + "\n" + textwrap.fill(note, width=width)
    if failed_parity:
        footer += "\n" + textwrap.fill(
            "† At least one variant failed a strict numerical check; timings retained. "
            "See reports/backend-performance.md.",
            width=width,
        )
    footer_text = fig.text(0.02, 0.015, footer, fontsize=8, va="bottom")
    fig.subplots_adjust(
        left=0.31 if len(panels) == 1 else 0.23,
        right=0.98,
        top=1 - 0.95 / height,
        bottom=(0.5 + 0.12 * len(footer.splitlines())) / height,
        wspace=0.15,
    )
    # Measure the actual multiline labels and footer instead of estimating their height.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bottom = min(axis.get_tightbbox(renderer).y0 for axis in axes[0])
    footer_top = footer_text.get_window_extent(renderer).y1
    clearance = footer_top + 0.18 * fig.dpi - axes_bottom
    if clearance > 0:
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + clearance / fig.bbox.height)
    for extension in ("svg", "png"):
        destination = output.with_suffix("." + extension)
        fig.savefig(destination, dpi=200, bbox_inches="tight", facecolor="white")
        if extension == "svg":
            # Matplotlib leaves spaces at the ends of multiline path coordinates.
            destination.write_text(
                "\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n"
            )
    plt.close(fig)


def export_figures(runs: list[Row], summaries: list[Row], output: Path) -> None:
    """Separate datasets and execution modes; emphasize first-call cost for knowledge bases."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 9, "axes.labelsize": 10}
    )
    for index, run in enumerate(runs, 1):
        rows = [row for row in summaries if row["input_directory"] == run["directory"]]
        for mode in sorted({row["mode"] for row in rows}):
            selected = [row for row in rows if row["mode"] == mode]
            profile = run["metadata"]["profile"]
            prefix = output / f"{index:02d}-{profile}-{mode}"
            execution = "TF traced / Torch eager" if mode == "default" else "explicit eager mode"
            title = f"{Path(run['directory']).name} · {execution}"
            plot_panels(
                selected,
                [("warm_step_ms", "Warmed training step (ms, log scale)", 1)],
                title + "\nWarmed training step time",
                prefix.with_name(prefix.name + "-warm"),
                True,
                "Warm timings use each process's median of measured blocks per step.",
            )
            kb = [row for row in selected if row["kind"] in ("kb_facts", "typed", "transitive")]
            plot_panels(
                kb or selected,
                [
                    ("cold_step_s", "First training-path call (ms)\nafter validation", 1000),
                    ("warm_step_ms", "Warmed training step (ms)", 1),
                ],
                title
                + (
                    "\nKnowledge-base first call and warmed steps"
                    if kb
                    else "\nFirst call and warmed steps"
                ),
                prefix.with_name(prefix.name + "-first-vs-warm"),
                True,
                "First call includes tracing where applicable; import/build are excluded.",
            )
            plot_panels(
                selected,
                [
                    ("import_rss_mib", "RSS after imports (MiB)", 1),
                    ("peak_rss_mib", "Full-run peak RSS (MiB)", 1),
                ],
                title + "\nImport baseline and full-run memory",
                prefix.with_name(prefix.name + "-memory"),
                False,
                "Full-run worker peak includes eager correctness validation and training.",
            )


def main() -> None:
    """Read completed benchmark directories and export figures plus auditable data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="Completed benchmark output directories"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Directory for figures and tables"
    )
    args = parser.parse_args()
    directories = [path.resolve() for path in args.inputs]
    if len(set(directories)) != len(directories):
        parser.error("Each input directory must be supplied only once.")
    runs = [load_run(directory) for directory in directories]
    rows = [row for run in runs for row in summarize_run(run)]
    if not rows:
        parser.error("The inputs contain no benchmark results.")
    args.output.mkdir(parents=True, exist_ok=True)
    export_tables(runs, rows, args.output)
    export_figures(runs, rows, args.output)
    print(f"Wrote {len(rows)} summary rows and SVG/PNG figures to {args.output.resolve()}")


if __name__ == "__main__":
    main()
