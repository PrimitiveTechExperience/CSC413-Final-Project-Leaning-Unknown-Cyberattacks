import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import rescore_nextcall  # noqa: E402
import run_nextcall  # noqa: E402
from lidds_gen.data.experiment import EncodedSplit  # noqa: E402
from lidds_gen.models.nextcall import NextCallLSTM, NextCallTransformer, call_nll, shift_right  # noqa: E402
from lidds_gen.training.nextcall import (  # noqa: E402
    CALL_RULES, aggregate_calls, train_nextcall, window_rule_scores, window_scores)

V = 8


def models():
    torch.manual_seed(0)
    return [NextCallLSTM(V, embed_dim=16, hidden_size=16, dropout=0.0),
            NextCallTransformer(V, d_model=16, num_heads=2, ff_dim=32, dropout=0.0, max_length=20)]


def test_shift_right_feeds_previous_call():
    tokens = torch.tensor([[3, 4, 5]])
    assert shift_right(tokens, 9).tolist() == [[9, 3, 4]]


@pytest.mark.parametrize("model", models(), ids=["lstm", "transformer"])
def test_prediction_at_t_ignores_calls_at_and_after_t(model):
    model.eval()
    a = torch.tensor([[2, 3, 4, 5, 6, 7]])
    b = a.clone()
    b[0, 3:] = torch.tensor([7, 2, 3])
    lengths = torch.tensor([6])
    la, lb = model(a, lengths), model(b, lengths)
    assert la.shape == (1, 6, V)
    assert torch.allclose(la[0, :4], lb[0, :4], atol=1e-5)  # position 3 sees only calls 0..2
    assert not torch.allclose(la[0, 4:], lb[0, 4:], atol=1e-5)


@pytest.mark.parametrize("model", models(), ids=["lstm", "transformer"])
def test_padding_does_not_change_scores(model):
    model.eval()
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4, 0, 0], [5, 6, 7, 2, 3]])
    s = call_nll(model(short, torch.tensor([3])), short, torch.tensor([3]))
    p = call_nll(model(padded, torch.tensor([3, 5])), padded, torch.tensor([3, 5]))
    assert torch.allclose(s[0], p[0, :3], atol=1e-5)
    assert p[0, 3:].abs().sum() == 0


def test_training_on_a_pattern_scores_a_new_pattern_higher():
    pattern = np.array([2, 3, 4, 5] * 5)
    train = EncodedSplit([pattern] * 64, [0] * 64, [20] * 64, [""] * 64)
    test = EncodedSplit([pattern, np.array([5, 4, 3, 2] * 5)], [0, 1], [20, 20], ["", ""])
    cfg = {"seed": 0, "data": {"max_length": 20},
           "training": {"batch_size": 16, "num_workers": 0, "lr": 1e-2, "weight_decay": 0.0, "epochs": 15,
                        "early_stopping_patience": 3}}
    torch.manual_seed(0)
    model = NextCallLSTM(V, embed_dim=16, hidden_size=16, dropout=0.0)
    model, history = train_nextcall(model, train, train, cfg, torch.device("cpu"))
    assert history[-1]["val_loss"] < history[0]["val_loss"]
    scores = window_scores(model, test, cfg, torch.device("cpu"))
    assert scores[1] > scores[0] + 1.0


def test_aggregate_calls_ignores_padding():
    nll = torch.tensor([[1.0, 3.0, 2.0, 9.0], [4.0, 0.0, 0.0, 0.0]])
    rank = torch.tensor([[0, 5, 1, 7], [2, 0, 0, 0]])
    s = aggregate_calls(nll, rank, torch.tensor([3, 1]))
    assert torch.allclose(s["mean"], torch.tensor([2.0, 4.0]))
    assert torch.allclose(s["max"], torch.tensor([3.0, 4.0]))  # the padded 9.0 is ignored
    assert torch.allclose(s["top10"], torch.tensor([3.0, 4.0]))  # ceil(0.1 * 3) = 1 call
    assert torch.allclose(s["miss1"], torch.tensor([2 / 3, 1.0]))
    assert torch.allclose(s["miss3"], torch.tensor([1 / 3, 0.0]))
    long = aggregate_calls(torch.arange(20.0).unsqueeze(0), torch.zeros(1, 20), torch.tensor([20]))
    assert long["top10"].item() == 18.5  # mean of the two largest of 20


def test_window_rule_scores_mean_matches_window_scores():
    split = EncodedSplit([np.array([2, 3, 4, 5]), np.array([5, 4, 3])], [0, 1], [4, 3], ["", ""])
    cfg = {"data": {"max_length": 20}, "training": {"batch_size": 2, "num_workers": 0}}
    model = models()[0]
    rules = window_rule_scores(model, split, cfg, torch.device("cpu"))
    assert set(rules) == set(CALL_RULES)
    assert np.allclose(rules["mean"], window_scores(model, split, cfg, torch.device("cpu")), atol=1e-6)


def test_leave_one_out_choice_never_uses_the_target():
    auroc = {"A": {"mean": 0.5, "max": 0.9}, "B": {"mean": 0.8, "max": 0.6}, "C": {"mean": 0.8, "max": 0.6}}
    choice = rescore_nextcall.leave_one_out_choice(auroc, rules=("mean", "max"))
    assert choice == {"A": "mean", "B": "max", "C": "max"}  # A's own 0.9 does not count for A
    tie = rescore_nextcall.leave_one_out_choice({"A": {"mean": 0.6, "max": 0.6}, "B": {"mean": 0.6, "max": 0.6}},
                                                rules=("mean", "max"))
    assert set(tie.values()) == {"mean"}


def test_benign_vocabulary_maps_unseen_calls_to_unk():
    mapping = run_nextcall.benign_vocabulary([np.array([4, 2]), np.array([2, 7])], storage_size=9)
    assert mapping[[2, 4, 7]].tolist() == [2, 3, 4]
    assert set(mapping[[0, 1, 3, 5, 6, 8]].tolist()) == {1}
