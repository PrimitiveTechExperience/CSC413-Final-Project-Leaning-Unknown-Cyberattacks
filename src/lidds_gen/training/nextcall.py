"""Training and scoring for the next-call prediction models (benign windows only)."""
from __future__ import annotations

import copy
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from ..data.experiment import EncodedSplit
from ..models.nextcall import call_nll
from .loop import _loader, learning_rate


def window_scores(model: nn.Module, split: EncodedSplit, cfg: dict[str, Any], device: torch.device) -> np.ndarray:
    """Mean negative log-likelihood per window (higher = less like the training data)."""
    model.eval()
    out = []
    with torch.no_grad():
        for tokens, lengths, _ in _loader(split, cfg, shuffle=False, seed=0):
            tokens, lengths = tokens.to(device), lengths.to(device)
            nll = call_nll(model(tokens, lengths), tokens, lengths)
            out.append((nll.sum(1) / lengths).cpu())
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros(0)


# Window scores built from the per-call predictions, fixed before any of them was evaluated.
# "mean" is the score above; the others weight the most surprising calls more, because an
# attack can be a few unusual calls inside an otherwise normal window.
CALL_RULES = ("mean", "top10", "max", "miss1", "miss3")


def aggregate_calls(nll: torch.Tensor, rank: torch.Tensor, lengths: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-window scores from per-call NLL and rank (B, T; padding ignored).

    mean  : mean NLL per call
    top10 : mean NLL of the worst ceil(10%) of the window's calls
    max   : NLL of the single most surprising call
    miss1 : fraction of calls that were not the model's top prediction
    miss3 : fraction of calls not among the model's top 3 predictions
    """
    T = nll.size(1)
    lengths = lengths.to(nll.device)
    keep = torch.arange(T, device=nll.device).unsqueeze(0) < lengths.unsqueeze(1)
    n = lengths.to(nll.dtype)
    masked = nll.masked_fill(~keep, float("-inf"))
    worst = masked.sort(dim=1, descending=True).values.masked_fill(~keep, 0.0)
    k = torch.clamp((lengths.long() + 9) // 10, min=1)  # ceil(10% of the calls), at least 1
    top = worst.cumsum(1).gather(1, (k - 1).unsqueeze(1)).squeeze(1) / k.to(nll.dtype)
    return {
        "mean": (nll * keep).sum(1) / n,
        "top10": top,
        "max": masked.max(1).values,
        "miss1": ((rank >= 1) & keep).sum(1).to(nll.dtype) / n,
        "miss3": ((rank >= 3) & keep).sum(1).to(nll.dtype) / n,
    }


def window_rule_scores(model: nn.Module, split: EncodedSplit, cfg: dict[str, Any],
                       device: torch.device) -> dict[str, np.ndarray]:
    """Every rule in CALL_RULES for every window of ``split`` (in order)."""
    model.eval()
    out: dict[str, list[torch.Tensor]] = {r: [] for r in CALL_RULES}
    with torch.no_grad():
        for tokens, lengths, _ in _loader(split, cfg, shuffle=False, seed=0):
            tokens, lengths = tokens.to(device), lengths.to(device)
            logits = model(tokens, lengths)
            nll = call_nll(logits, tokens, lengths)
            true = logits.gather(-1, tokens.unsqueeze(-1))
            rank = (logits > true).sum(-1)
            for rule, value in aggregate_calls(nll, rank, lengths).items():
                out[rule].append(value.cpu())
    return {r: torch.cat(v).numpy().astype(np.float64) for r, v in out.items()}


def _mean_call_nll(model, split, cfg, device) -> float:
    model.eval()
    total, calls = 0.0, 0
    with torch.no_grad():
        for tokens, lengths, _ in _loader(split, cfg, shuffle=False, seed=0):
            tokens, lengths = tokens.to(device), lengths.to(device)
            total += call_nll(model(tokens, lengths), tokens, lengths).sum().item()
            calls += int(lengths.sum())
    return total / max(calls, 1)


def train_nextcall(model: nn.Module, train: EncodedSplit, val: EncodedSplit, cfg: dict[str, Any],
                   device: torch.device, progress: Callable[[dict[str, Any]], None] | None = None,
                   ) -> tuple[nn.Module, list[dict[str, float]]]:
    """Minimize the mean per-call NLL with Adam; early stopping on validation NLL with the
    same epochs and patience as the classifiers. Returns the best-validation model."""
    tcfg = cfg["training"]
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate(cfg), weight_decay=tcfg["weight_decay"])
    best, best_state, patience, history = float("inf"), None, 0, []
    for epoch in range(tcfg["epochs"]):
        start = time.perf_counter()
        model.train()
        total, calls = 0.0, 0
        for tokens, lengths, _ in _loader(train, cfg, shuffle=True, seed=cfg["seed"] + epoch):
            tokens, lengths = tokens.to(device), lengths.to(device)
            nll = call_nll(model(tokens, lengths), tokens, lengths)
            n = int(lengths.sum())
            loss = nll.sum() / n
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * n
            calls += n
        val_loss = _mean_call_nll(model, val, cfg, device)
        history.append({"epoch": epoch, "train_loss": total / max(calls, 1), "val_loss": val_loss,
                        "epoch_seconds": time.perf_counter() - start})
        if progress is not None:
            progress({"epoch": epoch, "epochs": tcfg["epochs"], "history": history})
        if val_loss < best:
            best, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= tcfg["early_stopping_patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
