from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

LOGGER = logging.getLogger(__name__)


def _format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (float, int)):
        return f"{float(value):.4f}"
    return str(value)


def paired_bootstrap(
    baseline_scores: List[float],
    variant_scores: List[float],
    n_samples: int,
    seed: int,
) -> Dict[str, float]:
    if not baseline_scores or not variant_scores:
        return {"delta_mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    n = min(len(baseline_scores), len(variant_scores))
    base = np.asarray(baseline_scores[:n], dtype=np.float64)
    var = np.asarray(variant_scores[:n], dtype=np.float64)

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_samples):
        idx = rng.integers(0, n, size=n)
        deltas.append(float(np.mean(var[idx] - base[idx])))

    deltas_arr = np.asarray(deltas)
    p_left = float(np.mean(deltas_arr <= 0.0))
    p_right = float(np.mean(deltas_arr >= 0.0))
    p_value = 2.0 * min(p_left, p_right)

    return {
        "delta_mean": float(np.mean(deltas_arr)),
        "ci_low": float(np.percentile(deltas_arr, 2.5)),
        "ci_high": float(np.percentile(deltas_arr, 97.5)),
        "p_value": min(1.0, p_value),
    }


def _metric_table(evaluations: List[Dict[str, Any]]) -> str:
    headers = [
        "experiment",
        "CIDEr",
        "SPICE",
        "BLEU-4",
        "METEOR",
        "CHAIRs",
        "CHAIRi",
        "latency_p95_ms_per_image",
    ]

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for ev in evaluations:
        metrics = ev.get("metrics", {})
        row = [ev.get("experiment", "unknown")]
        row.extend(_format_metric(metrics.get(key)) for key in headers[1:])
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_report(results: Dict[str, Any], bootstrap_samples: int, seed: int) -> str:
    evaluations = results.get("evaluations", [])
    if not evaluations:
        raise ValueError("No evaluations found in results payload")

    baseline = next((e for e in evaluations if e.get("experiment") == "baseline"), evaluations[0])
    baseline_name = baseline.get("experiment", "baseline")

    lines: List[str] = []
    lines.append("# Grounded Retrieval-Augmented Captioning Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        f"Evaluated split: `{results.get('split', 'val')}` across {len(evaluations)} experiment(s). "
        f"Baseline is `{baseline_name}`."
    )
    lines.append("")
    lines.append("## Metrics")
    lines.append(_metric_table(evaluations))
    lines.append("")

    lines.append("## Paired Bootstrap Tests (CIDEr/SPICE)")
    for ev in evaluations:
        if ev is baseline:
            continue

        lines.append(f"### {ev.get('experiment', 'variant')} vs {baseline_name}")
        for metric in ("CIDEr", "SPICE"):
            base_scores = baseline.get("per_sample_scores", {}).get(metric, [])
            var_scores = ev.get("per_sample_scores", {}).get(metric, [])
            if not base_scores or not var_scores:
                lines.append(f"- {metric}: unavailable (per-sample scores missing)")
                continue

            stats = paired_bootstrap(
                baseline_scores=[float(x) for x in base_scores],
                variant_scores=[float(x) for x in var_scores],
                n_samples=bootstrap_samples,
                seed=seed,
            )
            lines.append(
                "- "
                f"{metric}: delta_mean={stats['delta_mean']:.4f}, "
                f"95% CI=[{stats['ci_low']:.4f}, {stats['ci_high']:.4f}], "
                f"p-value={stats['p_value']:.4f}"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("- CHAIRs/CHAIRi are computed via category-token overlap against ground-truth instance labels.")
    lines.append("- Latency is measured as p95 ms/image after warmup steps.")
    lines.append("- CIDEr/SPICE may be unavailable when external metric dependencies are missing at runtime.")
    lines.append("")
    return "\n".join(lines)


def report_main(config_path: str, results_path: str | None = None) -> Path:
    import yaml

    with Path(config_path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    output_dir = Path(cfg.get("run", {}).get("output_dir", "artifacts"))
    if results_path is None:
        results_path = str(output_dir / "results.json")

    results_file = Path(results_path)
    if not results_file.exists():
        raise FileNotFoundError(f"Results file not found: {results_file}")

    with results_file.open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    bootstrap_samples = int(cfg.get("eval", {}).get("bootstrap_samples", 1000))
    seed = int(cfg.get("run", {}).get("seed", 42))
    report = build_report(results, bootstrap_samples=bootstrap_samples, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.md"
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(report)

    LOGGER.info("Wrote report to %s", report_path)
    return report_path
