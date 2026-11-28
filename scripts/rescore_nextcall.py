"""Rescore the trained next-call models with window scores that weight surprising calls more.

The models from scripts/run_nextcall.py are not retrained or changed. Their score is the
mean NLL per call, which can hide a few unusual calls inside a long, otherwise normal
window. This script computes the window scores in
``lidds_gen.training.nextcall.CALL_RULES`` (fixed before any was evaluated) and picks one
rule per target without that target's test labels:

  * rule : for each target, the rule with the highest mean test AUROC over the *other*
           14 targets (leave one target out); ties go to the earlier rule in CALL_RULES,
           so "mean" wins any tie
  * τ    : as before, the lowest score with FPR <= 1% on the target's benign validation
           windows

Every rule's result on every target is also saved, so the choice can be checked.
Recomputed "mean" scores are compared with each run's saved test_predictions.npz.

    python scripts/rescore_nextcall.py --config configs/local-gpu.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lidds_gen.config import load_config  # noqa: E402
from lidds_gen.data import SCENARIOS  # noqa: E402
from lidds_gen.evaluation import compute_metrics, metrics_by_length  # noqa: E402
from lidds_gen.models import build_nextcall_model  # noqa: E402
from lidds_gen.training.loop import resolve_device  # noqa: E402
from lidds_gen.training.nextcall import CALL_RULES, window_rule_scores  # noqa: E402
from run_nextcall import MODELS, encode  # noqa: E402
from run_stide import fpr_threshold, stide_windows  # noqa: E402


def score_scenario(cfg: dict[str, Any], scenario: str, models: Sequence[str], nextcall_root: Path,
                   scores_root: Path, device: torch.device, overwrite: bool) -> None:
    todo = [m for m in models if overwrite or not (scores_root / f"nextcall_{m}" / f"{scenario}.npz").exists()]
    if not todo:
        print(f"[skip] {scenario}: scored", flush=True)
        return
    raw, _ = stide_windows(cfg, scenario)
    for model_name in todo:
        run = nextcall_root / f"nextcall_{model_name}" / "held_out" / scenario
        mapping = np.load(run / "storage_to_model_ids.npy")
        model = build_nextcall_model(model_name, int(mapping.max()) + 1, cfg["model"], cfg["data"]["max_length"])
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
        model.to(device)
        splits = {name: encode(raw[name], mapping) for name in ("val", "test")}
        scores = {name: window_rule_scores(model, split, cfg, device) for name, split in splits.items()}
        with np.load(run / "test_predictions.npz", allow_pickle=False) as saved:
            if not (np.array_equal(saved["label"], raw["test"]["labels"])
                    and np.allclose(saved["prob"], scores["test"]["mean"], atol=1e-4)):
                raise ValueError(f"{model_name} {scenario}: recomputed scores differ from {run}")
        out = scores_root / f"nextcall_{model_name}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{scenario}.npz", label=raw["test"]["labels"],
                            target_length=raw["test"]["target_lengths"],
                            **{f"{split}_{rule}": v for split, rules in scores.items() for rule, v in rules.items()})
        print(f"{model_name:11s} {scenario:22s} scored ({len(raw['val']['labels'])} val, "
              f"{len(raw['test']['labels'])} test windows)", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def leave_one_out_choice(auroc: Mapping[str, Mapping[str, float]],
                         rules: Sequence[str] = CALL_RULES) -> dict[str, str]:
    """For each target, the rule with the best mean AUROC over all other targets."""
    choice = {}
    for target in auroc:
        others = [s for s in auroc if s != target]
        means = [np.mean([auroc[s][r] for s in others]) for r in rules]
        choice[target] = rules[int(np.argmax(means))]  # argmax keeps the first of tied rules
    return choice


def evaluate(scores_root: Path, out_root: Path, scenarios: Sequence[str], models: Sequence[str],
             max_fpr: float) -> list[list[Any]]:
    rows = []
    for model_name in models:
        results: dict[str, dict[str, dict[str, Any]]] = {}
        data = {}
        for s in scenarios:
            path = scores_root / f"nextcall_{model_name}" / f"{s}.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                data[s] = {k: z[k] for k in z.files}
            results[s] = {}
            for rule in CALL_RULES:
                tau = fpr_threshold(data[s][f"val_{rule}"], max_fpr)
                results[s][rule] = compute_metrics(data[s]["label"], data[s][f"test_{rule}"], tau)
        if len(results) < 2:
            continue
        choice = leave_one_out_choice({s: {r: m["auroc"] for r, m in res.items()} for s, res in results.items()})
        for s, rule in choice.items():
            d = data[s]
            tau = results[s][rule]["threshold"]
            result = {
                "experiment": {"model": f"nextcall_{model_name}_rescored", "setting": "held_out", "scenario": s,
                               "score": rule, "rule_choice": "best mean test AUROC over the other targets",
                               "threshold_rule": f"benign validation FPR <= {max_fpr}"},
                "rules": list(CALL_RULES),
                "chosen_rule": rule,
                "val_benign_fpr_at_tau": float(np.mean(d[f"val_{rule}"] >= tau)),
                "test": results[s][rule],
                "test_by_length": metrics_by_length(d["label"], d[f"test_{rule}"], d["target_length"], tau),
                "all_rules": results[s],
            }
            run_dir = out_root / f"nextcall_{model_name}_rescored" / "held_out" / s
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            rows.append([model_name, s, rule] + [f"{results[s][r]['auroc']:.4f}" for r in CALL_RULES]
                        + [f"{results[s][rule][k]:.4f}" for k in ("auroc", "auprc", "f1", "fpr")])
        means = {r: np.mean([results[s][r]["auroc"] for s in results]) for r in CALL_RULES}
        f1 = {r: np.mean([results[s][r]["f1"] for s in results]) for r in CALL_RULES}
        print(f"{model_name}: mean AUROC " + "  ".join(f"{r} {means[r]:.3f}" for r in CALL_RULES))
        print(f"{model_name}: mean F1    " + "  ".join(f"{r} {f1[r]:.3f}" for r in CALL_RULES))
        counts = {r: list(choice.values()).count(r) for r in CALL_RULES if r in choice.values()}
        print(f"{model_name}: chosen rule per target {counts}")
    path = out_root / "rescored_summary.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Model", "Scenario", "Chosen rule"] + [f"AUROC {r}" for r in CALL_RULES]
                        + ["AUROC", "AUPRC", "F1", "FPR"])
        writer.writerows(rows)
    print(f"Summary: {path}")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml", help="the config the grid was run with")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--nextcall-root", default=None, help="run_nextcall.py output (default: <results_root>_nextcall)")
    ap.add_argument("--out", default=None, help="output root (default: <results_root>_nextcall_rescored)")
    ap.add_argument("--overwrite", action="store_true", help="recompute cached per-window scores")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    results_root = Path(cfg["paths"]["results_root"])
    nextcall_root = Path(args.nextcall_root or results_root.with_name(results_root.name + "_nextcall"))
    out_root = Path(args.out or results_root.with_name(results_root.name + "_nextcall_rescored"))
    scores_root = out_root / "scores"
    device = resolve_device(cfg["training"]["device"])
    scenarios = args.scenarios or cfg["data"].get("scenarios", SCENARIOS)
    print(f"Rescoring {nextcall_root} -> {out_root} (device {device}); rules {', '.join(CALL_RULES)}", flush=True)
    for scenario in scenarios:
        score_scenario(cfg, scenario, args.models, nextcall_root, scores_root, device, args.overwrite)
    evaluate(scores_root, out_root, scenarios, args.models, args.max_fpr)


if __name__ == "__main__":
    main()
