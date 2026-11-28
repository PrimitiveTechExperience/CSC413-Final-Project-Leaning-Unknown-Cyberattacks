"""Re-threshold the neural Held-out runs using only the target's benign validation data.

In the Held-out condition, τ is chosen for F1 on the other 14 scenarios' validation
data. Those contain strongly separable attacks, so τ ends up at 0.89–0.95 and most
unseen attack windows score below it. This script keeps each trained Held-out model
and its test scores unchanged and only replaces the threshold rule with the one
STIDE uses: the lowest τ whose false-positive rate on the target's *benign*
validation windows is at most --max-fpr (default 1%).

The Held-out runs never use the target's validation recordings (train keeps only the
target's benign training recordings, validation uses the other scenarios), and the
benign validation recordings contain no attack, so no attack data from the target is
used. AUROC and AUPRC do not depend on τ and stay the same.

Each model's test predictions are recomputed and checked against the saved
``test_predictions.npz`` before anything is written.

    python scripts/benign_threshold.py --config configs/local-gpu.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lidds_gen.config import load_config  # noqa: E402
from lidds_gen.data import SCENARIOS  # noqa: E402
from lidds_gen.data.experiment import EncodedSplit, _split_seed  # noqa: E402
from lidds_gen.data.splits import resplit_recordings  # noqa: E402
from lidds_gen.data.store import load_scenario_metadata, load_scenario_windows, preprocessing_settings  # noqa: E402
from lidds_gen.data.vocab import Vocabulary  # noqa: E402
from lidds_gen.evaluation import compute_metrics, metrics_by_length  # noqa: E402
from lidds_gen.models import build_model  # noqa: E402
from lidds_gen.training import predict  # noqa: E402
from lidds_gen.training.loop import resolve_device  # noqa: E402
from run_stide import fpr_threshold  # noqa: E402

MODELS = ("lstm", "transformer")
TOLERANCE = 1e-4  # GPU kernels are not bit-exact between runs


def target_windows(cfg: dict[str, Any], scenario: str) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The target's benign validation windows and its test windows (sampled exactly as
    in the grid), as storage IDs, plus the scenario's token list."""
    root = Path(cfg["paths"]["processed_root"])
    caps = cfg["data"]["max_windows_per_split"] or {}
    meta = load_scenario_metadata(root, scenario)
    if meta.get("preprocessing") != preprocessing_settings(cfg):
        raise ValueError(f"{scenario}: preprocessing config differs from cache; use the grid's config")
    infos = resplit_recordings(meta["recordings"], seed=cfg["seed"], ratios=cfg["data"]["test_resplit"])
    membership = {r.key: r.split for r in infos if r.split == "test" or (r.split == "val" and not r.exploit)}
    store = load_scenario_windows(root, scenario)
    window_split = np.array([membership.get(r.key, "") for r in store.recordings])[store.recording_ids]
    out = {}
    for split in ("val", "test"):
        candidates = np.flatnonzero(window_split == split)
        cap = caps.get(split)
        if cap is not None and len(candidates) > int(cap):
            rng = np.random.default_rng(_split_seed(cfg["seed"], scenario, split))
            candidates = np.sort(rng.choice(candidates, size=int(cap), replace=False))
        out[split] = {
            "ids": [np.asarray(store.call_ids[store.offsets[i]:store.offsets[i + 1]], dtype=np.int64)
                    for i in candidates],
            "labels": store.labels[candidates].astype(int),
            "target_lengths": store.target_lengths[candidates].astype(int),
        }
    if out["val"]["labels"].any():
        raise ValueError(f"{scenario}: malicious window in benign validation recordings")
    return out, list(store.tokens)


def encode(windows: dict[str, Any], mapping: np.ndarray) -> EncodedSplit:
    n = len(windows["labels"])
    return EncodedSplit([mapping[ids] for ids in windows["ids"]], windows["labels"].tolist(),
                        windows["target_lengths"].tolist(), [""] * n)


def rethreshold(results_root: Path, out_root: Path, cfg: dict[str, Any], scenario: str, max_fpr: float,
                device: torch.device, overwrite: bool) -> list[dict[str, Any]]:
    todo = [m for m in MODELS if (results_root / m / "held_out" / scenario / "metrics.json").exists()
            and (overwrite or not (out_root / m / "held_out" / scenario / "metrics.json").exists())]
    if not todo:
        return []
    start = time.perf_counter()
    windows, tokens = target_windows(cfg, scenario)
    rows = []
    for model_name in todo:
        run = results_root / model_name / "held_out" / scenario
        run_cfg = load_config(run / "config.yaml")
        saved = np.load(run / "test_predictions.npz")
        if not (np.array_equal(saved["label"], windows["test"]["labels"])
                and np.array_equal(saved["target_length"], windows["test"]["target_lengths"])):
            raise ValueError(f"{run}: test windows differ; use the grid's config")
        vocab = Vocabulary.load(run / "vocab.json")
        mapping = np.asarray(vocab.encode(tokens), dtype=np.int64)
        model = build_model(model_name, len(vocab), run_cfg["model"], run_cfg["data"]["max_length"])
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
        model.to(device)
        with torch.no_grad():
            test_prob = predict(model, encode(windows["test"], mapping), run_cfg, device)
            val_prob = predict(model, encode(windows["val"], mapping), run_cfg, device)
        diff = float(np.max(np.abs(test_prob - saved["prob"])))
        if diff > TOLERANCE:
            raise ValueError(f"{run}: recomputed test scores differ from saved ones by {diff:.2e}")
        prob, labels, lengths = saved["prob"], saved["label"], saved["target_length"]
        old = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["test"]
        tau = fpr_threshold(val_prob, max_fpr)
        result = {
            "experiment": {"model": model_name, "setting": "held_out", "scenario": scenario,
                           "threshold_rule": f"target benign validation FPR <= {max_fpr}", "source_run": str(run)},
            "data": {"benign_val_windows": len(val_prob), "test_windows": len(labels),
                     "malicious_test_windows": int(labels.sum())},
            "val_benign_fpr_at_tau": float(np.mean(val_prob >= tau)),
            "original_threshold": old["threshold"],
            "max_abs_diff_from_saved_test_scores": diff,
            "runtime": {"seconds": time.perf_counter() - start},
            "test": compute_metrics(labels, prob, tau),
            "test_by_length": metrics_by_length(labels, prob, lengths, tau),
        }
        out = out_root / model_name / "held_out" / scenario
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        t = result["test"]
        print(f"{model_name:11s} {scenario:22s} tau {old['threshold']:.3f} -> {tau:.3f}  "
              f"F1 {old['f1']:.3f} -> {t['f1']:.3f}  recall {old['recall']:.3f} -> {t['recall']:.3f}  "
              f"FPR {old['fpr']:.3f} -> {t['fpr']:.3f}", flush=True)
        rows.append(result)
        del model
    return rows


def write_summary(out_root: Path, scenarios: Sequence[str]) -> Path:
    fields = ("Model", "Scenario", "Original τ", "Benign τ", "AUROC", "AUPRC", "F1", "Precision", "Recall", "FPR")
    rows = []
    for model in MODELS:
        for scenario in scenarios:
            path = out_root / model / "held_out" / scenario / "metrics.json"
            if path.exists():
                r = json.loads(path.read_text(encoding="utf-8"))
                t = r["test"]
                rows.append([model, scenario, f"{r['original_threshold']:.4f}", f"{t['threshold']:.4f}"]
                            + [f"{t[k]:.4f}" for k in ("auroc", "auprc", "f1", "precision", "recall", "fpr")])
    path = out_root / "benign_threshold_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml", help="the config the grid was run with")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--scenarios", nargs="*", default=None, help="targets (default: all)")
    ap.add_argument("--max-fpr", type=float, default=0.01,
                    help="false-positive budget on the target's benign validation windows")
    ap.add_argument("--out", default=None, help="output root (default: <results_root>_benign_tau)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    results_root = Path(cfg["paths"]["results_root"])
    out_root = Path(args.out) if args.out else results_root.with_name(results_root.name + "_benign_tau")
    device = resolve_device(cfg["training"]["device"])
    scenarios = args.scenarios or cfg["data"].get("scenarios", SCENARIOS)
    print(f"Writing to {out_root} (device {device})", flush=True)
    for scenario in scenarios:
        rethreshold(results_root, out_root, cfg, scenario, args.max_fpr, device, args.overwrite)
    print(f"Summary: {write_summary(out_root, scenarios)}")


if __name__ == "__main__":
    main()
