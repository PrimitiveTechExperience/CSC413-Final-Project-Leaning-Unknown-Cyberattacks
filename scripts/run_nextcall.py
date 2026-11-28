"""Next-call prediction (benign-only) LSTM / Transformer on each target's test windows.

A deep counterpart of STIDE. Per target scenario and model:
  train : windows from the target's *benign* training recordings
  val   : windows from the target's *benign* validation recordings (early stopping, τ)
  test  : exactly the test windows the classifier runs were scored on (cross-checked)

The model predicts every call from the calls before it in the window and is trained
to minimize the mean negative log-likelihood (NLL) per call. A test window's score is
its mean NLL per call. Like STIDE it never sees an attack, so every result is held-out
by construction; it uses less data than the classifier Held-out condition (no other
scenarios). The vocabulary is the calls in the target's benign training windows;
calls never seen there are <unk>, which the model never predicts, so they raise
the score.

τ is the lowest score whose false-positive rate on benign validation windows is at
most --max-fpr (1%, as for STIDE). Architecture, optimizer, batch size, learning rates,
epochs and early stopping are the classifiers' settings, unchanged.

    python scripts/run_nextcall.py --config configs/local-gpu.yaml
    python scripts/run_nextcall.py --config configs/local-gpu.yaml --models lstm --scenarios ZipSlip
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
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
from lidds_gen.data.experiment import EncodedSplit  # noqa: E402
from lidds_gen.data.vocab import UNK_ID  # noqa: E402
from lidds_gen.evaluation import compute_metrics, metrics_by_length  # noqa: E402
from lidds_gen.models import build_nextcall_model  # noqa: E402
from lidds_gen.training.loop import learning_rate, resolve_device  # noqa: E402
from lidds_gen.training.nextcall import train_nextcall, window_scores  # noqa: E402
from run_stide import check_test_windows, fpr_threshold, stide_windows  # noqa: E402

MODELS = ("lstm", "transformer")


def benign_vocabulary(train_sequences: Sequence[np.ndarray], storage_size: int) -> np.ndarray:
    """Map storage IDs to model IDs: calls in benign training windows get 2.., others <unk>."""
    seen = np.unique(np.concatenate(train_sequences))
    mapping = np.full(storage_size, UNK_ID, dtype=np.int64)
    mapping[seen] = np.arange(2, 2 + len(seen))
    return mapping


def encode(split: dict[str, Any], mapping: np.ndarray) -> EncodedSplit:
    n = len(split["labels"])
    return EncodedSplit([mapping[s] for s in split["sequences"]], split["labels"].tolist(),
                        split["target_lengths"].tolist(), [""] * n)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_scenario(cfg: dict[str, Any], scenario: str, models: Sequence[str], max_fpr: float, out_root: Path,
                 compare_root: Path | None, device: torch.device, overwrite: bool) -> None:
    todo = [m for m in models
            if overwrite or not (out_root / f"nextcall_{m}" / "held_out" / scenario / "metrics.json").exists()]
    if not todo:
        print(f"[skip] {scenario}: finished", flush=True)
        return
    start = time.perf_counter()
    raw, storage_size = stide_windows(cfg, scenario)
    test = raw["test"]
    checked = check_test_windows(compare_root, scenario, test["labels"], test["target_lengths"])
    mapping = benign_vocabulary(raw["train"]["sequences"], storage_size)
    splits = {name: encode(split, mapping) for name, split in raw.items()}
    vocab_size = int(mapping.max()) + 1
    unk_rate = {name: float(np.mean(np.concatenate(s.sequences) == UNK_ID)) for name, s in splits.items()}
    load_seconds = time.perf_counter() - start

    for model_name in todo:
        t0 = time.perf_counter()
        run_cfg = copy.deepcopy(cfg)
        run_cfg["experiment"]["model"] = model_name  # selects the model's learning rate
        set_seed(cfg["seed"])
        model = build_nextcall_model(model_name, vocab_size, cfg["model"], cfg["data"]["max_length"])

        def progress(status, name=model_name):
            h = status["history"][-1]
            print(f"  {name:11s} {scenario:22s} epoch {h['epoch']:2d}  train NLL {h['train_loss']:.4f}  "
                  f"val NLL {h['val_loss']:.4f}  ({h['epoch_seconds']:.0f}s)", flush=True)

        model, history = train_nextcall(model, splits["train"], splits["val"], run_cfg, device, progress)
        train_seconds = time.perf_counter() - t0
        val_score = window_scores(model, splits["val"], run_cfg, device)
        test_score = window_scores(model, splits["test"], run_cfg, device)
        tau = fpr_threshold(val_score, max_fpr)
        best = min(range(len(history)), key=lambda i: history[i]["val_loss"])
        result = {
            "experiment": {"model": f"nextcall_{model_name}", "setting": "held_out", "scenario": scenario,
                           "score": "mean next-call negative log-likelihood per call",
                           "threshold_rule": f"benign validation FPR <= {max_fpr}",
                           "lr": learning_rate(run_cfg)},
            "data": {name: {"windows": len(s), "malicious_windows": int(np.sum(s.labels)),
                            "unknown_call_rate": unk_rate[name]} for name, s in splits.items()},
            "vocab_size": vocab_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "history": history,
            "best_epoch": best + 1,
            "val_benign_fpr_at_tau": float(np.mean(val_score >= tau)),
            "checked_against": checked,
            "runtime": {"load_seconds": load_seconds, "training_seconds": train_seconds,
                        "elapsed_seconds": time.perf_counter() - t0, "device": str(device)},
            "test": compute_metrics(test["labels"], test_score, tau),
            "test_by_length": metrics_by_length(test["labels"], test_score, test["target_lengths"], tau),
        }
        run_dir = out_root / f"nextcall_{model_name}" / "held_out" / scenario
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run_dir / "model.pt")
        np.save(run_dir / "storage_to_model_ids.npy", mapping)
        np.savez_compressed(run_dir / "test_predictions.npz", prob=test_score, label=test["labels"],
                            target_length=test["target_lengths"])
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")  # completion marker
        t = result["test"]
        print(f"{model_name:11s} {scenario:22s} AUROC {t['auroc']:.3f}  AUPRC {t['auprc']:.3f}  F1 {t['f1']:.3f}  "
              f"FPR {t['fpr']:.3f}  ({len(history)} epochs, {train_seconds / 60:.1f} min)", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def write_summary(out_root: Path, scenarios: Sequence[str], models: Sequence[str]) -> Path:
    fields = ("Model", "Scenario", "AUROC", "AUPRC", "F1", "Precision", "Recall", "FPR", "Threshold", "Epochs")
    rows = []
    for m in models:
        for s in scenarios:
            path = out_root / f"nextcall_{m}" / "held_out" / s / "metrics.json"
            if path.exists():
                r = json.loads(path.read_text(encoding="utf-8"))
                t = r["test"]
                rows.append([m, s] + [f"{t[k]:.4f}" for k in ("auroc", "auprc", "f1", "precision", "recall", "fpr",
                                                              "threshold")] + [len(r["history"])])
    path = out_root / "nextcall_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml", help="the config the grid was run with")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--scenarios", nargs="*", default=None, help="targets (default: all configured)")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--out", default=None, help="output root (default: <results_root>_nextcall)")
    ap.add_argument("--compare-root", default=None, help="classifier results to cross-check test windows against "
                                                         "(default: paths.results_root)")
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    results_root = Path(cfg["paths"]["results_root"])
    out_root = Path(args.out) if args.out else results_root.with_name(results_root.name + "_nextcall")
    compare_root = None if args.no_compare else Path(args.compare_root or results_root)
    device = resolve_device(cfg["training"]["device"])
    scenarios = args.scenarios or cfg["data"].get("scenarios", SCENARIOS)
    print(f"Writing next-call results to {out_root} (device {device})", flush=True)
    failed = {}
    for scenario in scenarios:
        try:
            run_scenario(cfg, scenario, args.models, args.max_fpr, out_root, compare_root, device, args.overwrite)
        except Exception as exc:  # noqa: BLE001 - record and continue with the next target
            print(f"[fail] {scenario}: {exc!r}", flush=True)
            failed[scenario] = repr(exc)
    if failed:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "failed_runs.json").write_text(json.dumps(failed, indent=2), encoding="utf-8")
    print(f"Summary: {write_summary(out_root, scenarios, args.models)}")


if __name__ == "__main__":
    main()
