from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compare_metrics(baseline: dict[str, Any], candidate: dict[str, Any], tolerance: float = 0.0) -> dict[str, Any]:
    gates: dict[str, bool] = {}
    gates["macro_f1_and_per_label_metrics"] = candidate["macroF1"] + tolerance >= baseline["macroF1"] and all(
        candidate["perLabel"].get(label, {}).get(metric, -1.0) + tolerance >= values[metric]
        for label, values in baseline["perLabel"].items()
        for metric in ("precision", "recall", "f1", "f0.5")
    )
    gates["mixed_sentiment_f1"] = candidate["mixedSentimentMultiClauseF1"] + tolerance >= baseline["mixedSentimentMultiClauseF1"]
    gates["single_clause_contradiction_rate"] = candidate["singleClauseContradictionRate"] <= 0.0
    gates["calibration"] = (
        candidate["calibration"]["ece"] < 0.04
        and candidate["calibration"]["ece"] <= baseline["calibration"]["ece"] + tolerance
        and candidate["calibration"]["brierScore"] <= baseline["calibration"]["brierScore"] + tolerance
    )
    baseline_languages = baseline.get("languageMacroF1", {})
    candidate_languages = candidate.get("languageMacroF1", {})
    gates["language_sliced_macro_f1"] = all(
        candidate_languages.get(language, -1.0) + tolerance >= score
        for language, score in baseline_languages.items()
    )
    baseline_cpu = baseline["cpuBatch"]
    candidate_cpu = candidate["cpuBatch"]
    latency_ok = candidate_cpu["p95LatencyMs"] <= baseline_cpu["p95LatencyMs"] + tolerance
    baseline_ram = baseline_cpu.get("peakRssMb")
    candidate_ram = candidate_cpu.get("peakRssMb")
    ram_ok = baseline_ram is None or candidate_ram is not None and candidate_ram <= baseline_ram + tolerance
    gates["cpu_p95_and_peak_ram"] = latency_ok and ram_ok
    return {"passed": all(gates.values()), "gates": gates, "baselineVersion": baseline.get("modelVersion"), "candidateVersion": candidate.get("modelVersion")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-json", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()
    baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_json.read_text(encoding="utf-8"))
    result = compare_metrics(baseline, candidate, args.tolerance)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
