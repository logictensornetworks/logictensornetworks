"""Evaluate learned relations in common NumPy float64 and summarize paired learning runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

EPSILON = 1e-4
Metrics = dict[str, float | int | None]
GROUP_FIELDS = ("profile", "regime", "domain_size", "optimizer", "steps")
QUALITY_METRICS = (
    "accuracy",
    "auroc",
    "brier",
    "positive_accuracy",
    "negative_accuracy",
    "prevalence",
    "predicted_positive_rate",
    "supervised_sat",
    "transitivity_sat",
    "conditional_violation_rate",
    "unconditional_violation_rate",
    "antecedent_count",
    "violation_count",
)
# Two-sided 95% Student-t critical values for 1–30 degrees of freedom.
T975 = (
    12.706204736,
    4.302652730,
    3.182446305,
    2.776445105,
    2.570581836,
    2.446911851,
    2.364624252,
    2.306004135,
    2.262157163,
    2.228138852,
    2.200985160,
    2.178812830,
    2.160368656,
    2.144786688,
    2.131449546,
    2.119905299,
    2.109815578,
    2.100922040,
    2.093024054,
    2.085963447,
    2.079613845,
    2.073873068,
    2.068657610,
    2.063898562,
    2.059538553,
    2.055529439,
    2.051830516,
    2.048407142,
    2.045229642,
    2.042272456,
)


def _probabilities(values: ArrayLike) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError("Probabilities must be nonempty and finite.")
    if np.any((result < 0) | (result > 1)):
        raise ValueError("Probabilities must lie in [0, 1].")
    return result


def _binary_labels(labels: ArrayLike, count: int) -> NDArray[np.bool_]:
    result = np.asarray(labels)
    if result.shape != (count,) or not np.isin(result, [0, 1]).all():
        raise ValueError("Labels must be a matching vector of zeroes and ones.")
    return result.astype(np.bool_)


def predict_probabilities(
    weight: ArrayLike, bias: ArrayLike, pair_features: ArrayLike
) -> NDArray[np.float64]:
    """Evaluate a sigmoid linear relation in float64, preserving the supplied parameter values.

    Pairs have shape (N, 2*d), or equivalently (N, 2, d); weights have shape
    (2*d, 1) or (2*d,). No evaluation depends on the framework that trained them.
    """
    features = np.asarray(pair_features, dtype=np.float64)
    if features.ndim == 3 and features.shape[1] == 2:
        features = features.reshape(features.shape[0], -1)
    weights = np.asarray(weight, dtype=np.float64)
    intercept = np.asarray(bias, dtype=np.float64)
    if weights.ndim == 2 and weights.shape[1] == 1:
        weights = weights[:, 0]
    if features.ndim != 2 or weights.shape != (features.shape[1],) or intercept.size != 1:
        raise ValueError("Expected pairs (N, 2*d), weights (2*d, 1) and one bias.")
    if not all(np.isfinite(value).all() for value in (features, weights, intercept)):
        raise ValueError("Features and parameters must be finite.")
    logits = features @ weights + float(intercept.reshape(-1)[0])
    positive = logits >= 0
    probabilities = np.empty_like(logits)
    probabilities[positive] = 1 / (1 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    probabilities[~positive] = exponent / (1 + exponent)
    return probabilities


def binary_auroc(labels: ArrayLike, probabilities: ArrayLike) -> float | None:
    """Return rank-based AUROC with half-credit for ties; one-class data has no AUROC."""
    scores = _probabilities(probabilities)
    if scores.ndim != 1:
        raise ValueError("AUROC requires a vector of probabilities.")
    positive = _binary_labels(labels, len(scores))
    positive_count = int(positive.sum())
    negative_count = len(scores) - positive_count
    if positive_count == 0 or negative_count == 0:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ends = np.r_[starts[1:], len(scores)]
    ranks = np.repeat((starts + 1 + ends) / 2, ends - starts)
    positive_ranks = ranks[positive[order]].sum()
    return float(
        (positive_ranks - positive_count * (positive_count + 1) / 2)
        / (positive_count * negative_count)
    )


def _forall(truth: NDArray[np.float64]) -> float:
    return float(1 - np.sqrt(np.mean(np.square(1 - (1 - EPSILON) * truth))))


def classification_metrics(labels: ArrayLike, probabilities: ArrayLike) -> Metrics:
    """Measure classification at probability >= .5, including class-specific and prevalence data."""
    scores = _probabilities(probabilities)
    if scores.ndim != 1:
        raise ValueError("Classification requires a vector of probabilities.")
    positive = _binary_labels(labels, len(scores))
    decisions = scores >= 0.5
    positive_count = int(positive.sum())
    negative_count = len(scores) - positive_count
    return {
        "accuracy": float(np.mean(decisions == positive)),
        "auroc": binary_auroc(positive, scores),
        "brier": float(np.mean(np.square(scores - positive))),
        "positive_accuracy": float(np.mean(decisions[positive])) if positive_count else None,
        "negative_accuracy": float(np.mean(~decisions[~positive])) if negative_count else None,
        "prevalence": float(np.mean(positive)),
        "predicted_positive_rate": float(np.mean(decisions)),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "pair_count": len(scores),
        "supervised_sat": _forall(np.where(positive, scores, 1 - scores)),
    }


def transitivity_metrics(probabilities: ArrayLike) -> Metrics:
    """Evaluate stable fuzzy and crisp transitivity from rows [R(x,y), R(y,z), R(x,z)]."""
    scores = _probabilities(probabilities)
    if scores.ndim != 2 or scores.shape[1] != 3:
        raise ValueError("Transitivity requires one row of three probabilities per triple.")
    xy, yz, xz = scores.T
    antecedent = (EPSILON + (1 - EPSILON) * xy) * (EPSILON + (1 - EPSILON) * yz)
    antecedent = EPSILON + (1 - EPSILON) * antecedent
    truth = 1 - antecedent + antecedent * (1 - EPSILON) * xz
    crisp_antecedent = (xy >= 0.5) & (yz >= 0.5)
    antecedent_count = int(crisp_antecedent.sum())
    violation_count = int(np.sum(crisp_antecedent & (xz < 0.5)))
    return {
        "transitivity_sat": _forall(truth),
        "conditional_violation_rate": (
            violation_count / antecedent_count if antecedent_count else None
        ),
        "unconditional_violation_rate": violation_count / len(scores),
        "antecedent_count": antecedent_count,
        "violation_count": violation_count,
        "triple_count": len(scores),
    }


def evaluate_parameters(
    weight: ArrayLike,
    bias: ArrayLike,
    pair_features: ArrayLike,
    labels: ArrayLike,
    triple_features: ArrayLike,
) -> Metrics:
    """Evaluate classification and sampled held-out transitivity using the same float64 path."""
    triples = np.asarray(triple_features, dtype=np.float64)
    if triples.ndim != 3 or triples.shape[1] != 3:
        raise ValueError("Held-out triple features must have shape (T, 3, d).")
    probabilities = predict_probabilities(weight, bias, pair_features)
    edges = np.column_stack(
        [
            predict_probabilities(weight, bias, triples[:, [left, right], :])
            for left, right in ((0, 1), (1, 2), (0, 2))
        ]
    )
    return classification_metrics(labels, probabilities) | transitivity_metrics(edges)


def _group(config: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(config.get(field) for field in GROUP_FIELDS)


def _sample_sd(values: list[float]) -> float | None:
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def summarize_results(results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Compare matched seed pairs; intervals describe seed variation on one fixed dataset only."""
    groups = defaultdict(dict)
    for result in results:
        config = result["config"]
        key = (*_group(config), config["seed"])
        if config["mode"] in groups[key]:
            raise ValueError(f"Duplicate seed/mode result: {key}, {config['mode']}")
        groups[key][config["mode"]] = result
    paired, unavailable, metric_groups = [], [], defaultdict(list)
    for key, arms in sorted(groups.items()):
        identity = dict(zip((*GROUP_FIELDS, "seed"), key, strict=True))
        if any(mode not in arms or arms[mode]["status"] != "ok" for mode in ("native", "accurate")):
            unavailable.append(
                identity
                | {
                    "native_status": arms.get("native", {}).get("status", "missing"),
                    "accurate_status": arms.get("accurate", {}).get("status", "missing"),
                }
            )
            continue
        native, accurate = arms["native"], arms["accurate"]
        if native.get("evaluation_split") != accurate.get("evaluation_split"):
            raise ValueError(f"Paired runs evaluated different splits: {identity}")
        if native.get("dataset_sha256") != accurate.get("dataset_sha256"):
            raise ValueError(f"Paired runs used different datasets: {identity}")
        for metric in QUALITY_METRICS:
            left, right = native["final_metrics"].get(metric), accurate["final_metrics"].get(metric)
            available = left is not None and right is not None
            if available and not (math.isfinite(left) and math.isfinite(right)):
                raise ValueError(f"Nonfinite {metric}: {identity}")
            row = identity | {
                "evaluation_split": native.get("evaluation_split"),
                "metric": metric,
                "native": left,
                "accurate": right,
                "delta": right - left if available else None,
                "delta_x100": 100 * (right - left)
                if available and not metric.endswith("count")
                else None,
                "status": "paired" if available else "unavailable_metric",
            }
            paired.append(row)
            metric_groups[(*key[:-1], native.get("evaluation_split"), metric)].append(row)
    summary = []
    for key, rows in sorted(metric_groups.items()):
        identity = dict(zip((*GROUP_FIELDS, "evaluation_split", "metric"), key, strict=True))
        available = [row for row in rows if row["delta"] is not None]
        native = [row["native"] for row in available]
        accurate = [row["accurate"] for row in available]
        differences = [row["delta"] for row in available]
        count = len(available)
        native_sd, delta_sd = _sample_sd(native), _sample_sd(differences)
        mean = float(np.mean(differences)) if count else None
        standard_error = delta_sd / math.sqrt(count) if delta_sd is not None else None
        half_width = T975[count - 2] * standard_error if 2 <= count <= 31 else None
        summary.append(
            identity
            | {
                "paired_seeds": count,
                "unavailable_metric_pairs": len(rows) - count,
                "seeds": json.dumps([row["seed"] for row in available]),
                "native_mean": float(np.mean(native)) if count else None,
                "native_seed_sd": native_sd,
                "accurate_mean": float(np.mean(accurate)) if count else None,
                "accurate_seed_sd": _sample_sd(accurate),
                "delta_mean": mean,
                "delta_seed_sd": delta_sd,
                "delta_standard_error": standard_error,
                "delta_ci95_low": mean - half_width if half_width is not None else None,
                "delta_ci95_high": mean + half_width if half_width is not None else None,
                "ci_method": "descriptive_student_t_95"
                if half_width is not None
                else "unavailable",
                "delta_mean_x100": 100 * mean
                if mean is not None and not key[-1].endswith("count")
                else None,
                "absolute_delta_over_native_seed_sd": abs(mean) / native_sd if native_sd else None,
            }
        )
    return {"pairs": paired, "summary": summary, "unavailable_pairs": unavailable}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _prediction_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["regime"], row["domain_size"]].append(row)
    summary = []
    for (regime, size), records in sorted(groups.items()):
        metrics = sorted(
            set().union(*(record.keys() for record in records)) - {"regime", "domain_size", "seed"}
        )
        for metric in metrics:
            values = [record[metric] for record in records if record.get(metric) is not None]
            summary.append(
                {
                    "regime": regime,
                    "domain_size": size,
                    "metric": metric,
                    "paired_seeds": len(values),
                    "mean": float(np.mean(values)) if values else None,
                    "seed_sd": _sample_sd(values),
                    "min": min(values, default=None),
                    "max": max(values, default=None),
                }
            )
    return summary


def _save_figure(figure: Any, output: Path) -> None:
    for extension in ("svg", "png"):
        destination = output.with_suffix("." + extension)
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        if extension == "svg":
            destination.write_text(
                "\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n"
            )


def plot_results(
    results: list[dict[str, Any]], summaries: dict[str, list[dict[str, Any]]], output: Path
) -> None:
    """Show validation learning, paired final quality and descriptive seed-difference intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 9})
    successful = [result for result in results if result["status"] == "ok"]
    regimes = sorted({_group(row["config"]) for row in successful}, key=lambda key: key[2])
    if not regimes:
        return
    colors = {"native": "#0072B2", "accurate": "#D55E00"}
    curve_metrics = ("accuracy", "auroc", "transitivity_sat")
    figure, axes = plt.subplots(
        len(regimes),
        3,
        figsize=(12, 2.8 * len(regimes) + 1.3),
        squeeze=False,
        sharex="col",
        sharey="col",
    )
    for index, regime in enumerate(regimes):
        for column, metric in enumerate(curve_metrics):
            axis = axes[index, column]
            for mode in ("native", "accurate"):
                selected = [
                    row
                    for row in successful
                    if _group(row["config"]) == regime and row["config"]["mode"] == mode
                ]
                by_step = defaultdict(list)
                for row in selected:
                    points = [
                        (point["step"], point["validation"].get(metric)) for point in row["curve"]
                    ]
                    points = [(step, value) for step, value in points if value is not None]
                    if points:
                        axis.plot(
                            *zip(*points, strict=True),
                            color=colors[mode],
                            alpha=0.14,
                            linewidth=0.7,
                        )
                    for step, value in points:
                        by_step[step].append(value)
                steps = sorted(by_step)
                means = np.array([np.mean(by_step[step]) for step in steps])
                deviations = np.array(
                    [
                        np.nan if len(by_step[step]) < 2 else _sample_sd(by_step[step])
                        for step in steps
                    ]
                )
                axis.plot(
                    steps,
                    means,
                    color=colors[mode],
                    linestyle="-" if mode == "native" else "--",
                    linewidth=1.8,
                    label=mode,
                )
                if steps:
                    axis.fill_between(
                        steps,
                        means - deviations,
                        means + deviations,
                        color=colors[mode],
                        alpha=0.09,
                    )
            axis.set_title(f"{regime[1]} · {metric.replace('_', ' ')}")
            axis.grid(alpha=0.2)
            if index == len(regimes) - 1:
                axis.set_xlabel("Training updates")
    axes[0, 0].legend(frameon=False)
    figure.suptitle("Validation learning curves · common float64 evaluation", fontweight="bold")
    figure.text(
        0.02,
        0.015,
        "Thin lines: individual seeds. Thick lines: seed means; shading (n≥2): ±1 seed SD, "
        "not a confidence interval.\nAll seeds share one fixed dataset; "
        "validation curves are not independent task replications.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.96))
    _save_figure(figure, output / "validation-learning")
    plt.close(figure)

    metrics = ("accuracy", "auroc", "brier")
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for column, metric in enumerate(metrics):
        scatter, delta = axes[:, column]
        all_values = []
        for index, regime in enumerate(regimes):
            pairs = [
                row
                for row in summaries["pairs"]
                if _group(row) == regime and row["metric"] == metric and row["delta"] is not None
            ]
            color = f"C{index}"
            native = [row["native"] for row in pairs]
            accurate = [row["accurate"] for row in pairs]
            all_values.extend(native + accurate)
            scatter.scatter(
                native,
                accurate,
                color=color,
                marker=("o", "s", "^")[index % 3],
                alpha=0.8,
                label=regime[1],
            )
            offsets = (
                np.linspace(-0.12, 0.12, len(pairs)) if len(pairs) > 1 else np.zeros(len(pairs))
            )
            delta.scatter(
                index + np.asarray(offsets),
                [100 * row["delta"] for row in pairs],
                color=color,
                alpha=0.65,
                s=22,
            )
            aggregate = next(
                (
                    row
                    for row in summaries["summary"]
                    if _group(row) == regime and row["metric"] == metric
                ),
                None,
            )
            if aggregate and aggregate["delta_mean"] is not None:
                error = None
                if aggregate["delta_ci95_low"] is not None:
                    error = [
                        [100 * (aggregate["delta_mean"] - aggregate["delta_ci95_low"])],
                        [100 * (aggregate["delta_ci95_high"] - aggregate["delta_mean"])],
                    ]
                delta.errorbar(
                    index,
                    100 * aggregate["delta_mean"],
                    yerr=error,
                    color=color,
                    fmt="D",
                    markersize=5,
                    capsize=3,
                )
        if all_values:
            low, high = min(all_values), max(all_values)
            margin = max((high - low) * 0.12, 1e-5)
            limits = (low - margin, high + margin)
            scatter.plot(limits, limits, color="#777777", linestyle=":", linewidth=1)
            scatter.set(xlim=limits, ylim=limits)
        scatter.set(
            title=metric.upper() if metric == "auroc" else metric.title(),
            xlabel="Native",
            ylabel="Accurate",
        )
        scatter.ticklabel_format(useOffset=False)
        delta.axhline(0, color="#777777", linewidth=0.8)
        delta.set_xticks(range(len(regimes)), [regime[1] for regime in regimes])
        delta.set_ylabel(
            "Accurate − native (percentage points)"
            if metric == "accuracy"
            else "(Accurate − native) ×100"
        )
        scatter.grid(alpha=0.2)
        delta.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(frameon=False)
    split = "/".join(sorted({row.get("evaluation_split", "unknown") for row in successful}))
    figure.suptitle(f"Paired final quality · {split} split", fontweight="bold")
    counts = []
    for regime in regimes:
        count = sum(
            _group(row) == regime and row["metric"] == "accuracy" and row["delta"] is not None
            for row in summaries["pairs"]
        )
        counts.append(f"{regime[1]}={count}")
    figure.text(
        0.02,
        0.015,
        "Points: paired seeds. Diamonds: mean differences; bars: descriptive 95% Student-t "
        "intervals (small n).\nOne fixed dataset/task; these intervals are not evidence "
        "of statistical equivalence. Lower Brier is better.\n"
        f"Paired seed counts: {', '.join(counts)}. Intervals are unavailable for n<2.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.96))
    _save_figure(figure, output / "paired-final-quality")
    plt.close(figure)


def main() -> None:
    """Summarize a completed results directory while preserving all original records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in (args.results / "results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    metadata_path = args.results / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    prediction_path = args.results / "paired_predictions.json"
    predictions = json.loads(prediction_path.read_text()) if prediction_path.exists() else []
    summaries = summarize_results(records)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "summary.csv", summaries["summary"])
    _write_csv(args.output / "paired_metrics.csv", summaries["pairs"])
    _write_csv(args.output / "unavailable_pairs.csv", summaries["unavailable_pairs"])
    _write_csv(args.output / "paired_predictions.csv", predictions)
    _write_csv(args.output / "prediction_summary.csv", _prediction_summary(predictions))
    bundle = {
        "schema_version": 1,
        "metadata": metadata,
        "results": records,
        "paired_predictions": predictions,
        **summaries,
        "interpretation": {
            "delta": "accurate minus native, matched by seed and training configuration",
            "x100": "percentage points for accuracy/rates; scaled score units for AUROC/Brier",
            "sd": "sample standard deviation across seeds; unavailable for n < 2",
            "ci": (
                "descriptive 95% Student-t interval for n=2..31 paired seeds; otherwise unavailable"
            ),
            "limits": "one fixed dataset/task, small seed count; no formal equivalence test",
            "evaluation": (
                "both arms use identical NumPy float64 operations and fixed held-out pairs/triples"
            ),
        },
    }
    (args.output / "combined_results.json").write_text(
        json.dumps(bundle, indent=2, allow_nan=False) + "\n"
    )
    plot_results(records, summaries, args.output)
    print(f"Summarized {len(records)} runs into {args.output.resolve()}")


if __name__ == "__main__":
    main()
