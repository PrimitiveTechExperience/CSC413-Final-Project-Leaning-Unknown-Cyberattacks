# Beyond Known Attacks: Can Deep Learning Models Detect Previously Unknown Cyberattacks?

CSC413 final project. Ryan H. Lin, Sebastian Sperneac, Arman Hovhannisyan,
Evan Tao (University of Toronto Mississauga). The paper is in
[final_report/](final_report/); this README is a longer companion with every
table and figure behind it. See [Work distribution](#work-distribution) for who
did what. All numbers come from
[results_summary/results.md](results_summary/results.md).

Host-based intrusion detection systems watch the system calls a program makes.
Deep sequence models do well at telling benign from malicious call sequences,
but a high test score can mean two different things: the model learned what
malicious behaviour looks like in general, or it learned what *these particular
attacks* look like. Only the first helps against a vulnerability nobody has seen
yet.

We separate the two on [LID-DS-2021](https://github.com/LID-DS/LID-DS), a Linux
system-call dataset with 15 attack scenarios. We train an LSTM and a
Transformer encoder to classify windows of 50, 100, or 200 system-call names as
benign or malicious, and test each of the 15 scenarios as a target under three
conditions:

| Condition    | Training data | Target's attacks in training? | Threshold τ chosen on |
|--------------|---------------|-------------------------------|-----------------------|
| **Seen**       | target scenario only | yes | target's validation recordings |
| **Seen (all)** | all 15 scenarios | yes | validation recordings of all 15 |
| **Held-out**   | other 14 scenarios + target's benign recordings | **no** | validation recordings of the other 14 |

All three conditions are tested on exactly the same windows of the target
scenario, so the drop from Seen to Held-out measures how much of the detection
depends on having seen that attack. Seen (all) is the closest comparison: it
uses the same pool of training data as Held-out, plus the target's attacks
(training-set size and validation data still differ slightly; see
[Limitations](#limitations)).

## Main findings

1. **Withholding an attack costs most of the detection.** Averaged over the 15
   targets, AUROC falls from about 0.70–0.72 (Seen, Seen (all)) to about
   0.60–0.62 (Held-out). Compared with Seen (all), it is lower for 14 of 15
   targets with the LSTM and all 15 with the Transformer (sign test p ≤ 0.001).
   At the validation-chosen threshold the collapse is larger: mean F1 falls
   from 0.33–0.40 to under 0.08, and in 8 (LSTM) and 7 (Transformer) of the
   held-out targets the model flags no attack windows at all.
2. **Seen and Seen (all) score almost the same** (p = 0.30), suggesting that
   most of the gap reflects access to the target's own attacks rather than
   training on one scenario versus all 15 (training-set size and validation
   data still differ between Seen (all) and Held-out; see
   [Limitations](#limitations)).
3. **Transfer happens, but only for a few attacks.** Held-out AUROC stays high
   for the password brute force (0.84–0.86), the MySQL authentication bypass
   (0.84–0.85) and CouchDB (0.94), and for the nginx overflow with the LSTM
   (0.89). For every other target it is within 0.08 of chance (0.5). CouchDB
   is not real transfer (every method scores 0.944 on it), and without it the
   held-out means fall to 0.601 (LSTM) and 0.575 (Transformer).
4. **The LSTM and Transformer generalize about equally.** Neither is
   consistently better in the Seen or Held-out conditions; the LSTM is slightly
   better in Seen (all) (14 of 15 targets, mean AUROC +0.018), but that is
   about the size of the run-to-run variation.
5. **More context does not help with unseen attacks.** Held-out AUROC is flat
   across 50-, 100- and 200-call windows (0.60–0.63).
6. **On unseen attacks, the deep models are no better than simple
   baselines.** Held-out mean AUROC is 0.624 (LSTM) and 0.600 (Transformer),
   against 0.620 for a logistic regression on call counts trained the same way
   and 0.633 for STIDE, an anomaly detector that never sees any attack; no
   AUROC difference is significant, and STIDE has higher AUPRC (significantly
   so against the Transformer, p = 0.035). The deep models do beat the logistic
   regression once the attack is in training (Seen (all): 0.716 / 0.698
   against 0.635).
7. **Changing the training objective gives the best held-out AUROC.** The same
   LSTM and Transformer, trained only on the target's benign recordings to
   predict each next system call and scored by how surprised they are, reach
   held-out AUROC 0.660 / 0.659. They beat STIDE on 14 of 15 targets
   (p = 0.001), though only by about 0.03 AUROC, with similar AUPRC and
   similar F1 (0.28 against 0.33, no significant difference), and the
   Transformer beats its own held-out classifier (12 of 15, p = 0.035), but
   they are still below Seen (all). Training longer or rescoring windows by
   their most surprising calls did not improve them further. Setting τ from the target's benign
   windows instead of other scenarios' attacks also roughly doubles the
   held-out classifiers' F1 (0.08 → 0.15–0.16) without changing their AUROC.

![Test AUROC per target scenario](figures/auroc_by_scenario.png)

## Contents

- [Data](#data)
- [Models](#models)
- [Training and hyperparameters](#training-and-hyperparameters)
- [Results](#results)
- [Examples of successful and unsuccessful predictions](#examples-of-successful-and-unsuccessful-predictions)
- [Interpretation](#interpretation)
- [Limitations](#limitations)
- [Ethical considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Work distribution](#work-distribution)
- [Repository layout and reproduction](#repository-layout-and-reproduction)

Supplementary documentation: [docs/reproduction.md](docs/reproduction.md)
(data, pilot, full grid, analysis scripts) and [docs/gpu_setup.md](docs/gpu_setup.md)
(CUDA install, batch-size benchmark, troubleshooting). All tables are in
[results_summary/results.md](results_summary/results.md) (and as CSV next to it);
all figures are in [figures/](figures/).

## Data

We use the Leipzig Intrusion Detection Data Set, LID-DS-2021 (Grimmer et al.,
"Dataset Report: LID-DS 2021", *Critical Information Infrastructures
Security*, LNCS 13723, Springer, 2023), which is public at
[github.com/LID-DS/LID-DS](https://github.com/LID-DS/LID-DS). It runs a
vulnerable service in a Docker container, simulates normal users, and in attack
recordings adds an attacker that exploits a documented vulnerability. Each recording has a system-call trace and JSON metadata with the
exploit timestamps.

| Scenario | Vulnerable software | Attack | Steps |
|---|---|---|---|
| Bruteforce_CWE-307 | Web app login | Password brute force | single |
| CVE-2012-2122 | MySQL | Authentication bypass | single |
| CVE-2014-0160 | OpenSSL (Heartbleed) | Memory over-read | single |
| CVE-2017-7529 | nginx | Integer overflow / data leak | single |
| CVE-2018-3760 | Sprockets (Rails) | Path traversal | single |
| CVE-2019-5418 | Ruby on Rails | File content disclosure | single |
| CVE-2020-9484 | Apache Tomcat | Deserialisation → RCE | single |
| CWE-89-SQL-injection | DVWA | SQL injection | single |
| PHP_CWE-434 | DVWA | Malicious file upload | single |
| EPS_CWE-434 | EPS-to-SVG converter | Malicious file upload → RCE | single |
| ZipSlip | Java unzip service | Archive path traversal | single |
| CVE-2017-12635_6 | CouchDB | Privilege escalation → RCE | multi |
| CVE-2020-13942 | Apache Unomi | Expression injection → RCE | multi |
| CVE-2020-23839 | GetSimple CMS | XSS → RCE | multi |
| Juice-Shop | OWASP Juice Shop | Multiple web vulnerabilities | multi |

**Splits.** The official partitions put every attack recording in the test set,
so we re-split the official test recordings 70/15/15 at the *recording* level,
stratified by scenario and exploit flag (seed 413), and merge them with the
official benign training and validation recordings. No recording is ever in two
splits.

**Windows and labels.** We keep only system-call entry events (one token per
call, names only, no arguments) after each recording's warm-up, split each
recording into per-thread streams, and cut the streams into non-overlapping
windows whose length is drawn from {50, 100, 200} with a fixed seed. Short final
windows are kept and padding is masked. A window is malicious if it contains a
call at or after the first non-reconnaissance exploitation timestamp (only
CVE-2017-12635_6's port scan counts as reconnaissance). We use no data
augmentation: every window is an unmodified slice of a real recording.

**Window caps.** The full dataset has about 35.9M windows (4.3B calls). After
the recording-level split we keep a uniform random sample of at most 100k
training and 50k validation and test windows per scenario, with a seed that
depends only on the global seed, scenario and split. This bounds compute, keeps
large scenarios (CVE-2017-12635_6 alone has 11.3M windows) from dominating the
pooled training set, keeps validation and test at their natural class ratio, and
makes each target's test windows identical in every condition.

**Dataset statistics** (per scenario, from the single-scenario splits; recordings
in brackets contain an attack):

| Scenario | Train recs | Val recs | Test recs | Train windows | Test windows | % malicious (train / test) |
|---|---|---|---|---|---|---|
| Bruteforce_CWE-307 | 845 (97) | 196 (21) | 136 (21) | 63,057 | 9,132 | 11.1 / 15.0 |
| CVE-2012-2122 | 828 (84) | 192 (18) | 132 (18) | 100,000 | 36,188 | 72.0 / 73.4 |
| CVE-2014-0160 | 824 (84) | 192 (18) | 132 (18) | 14,932 | 2,433 | 4.5 / 7.2 |
| CVE-2017-7529 | 803 (83) | 180 (18) | 127 (18) | 8,597 | 1,462 | 15.5 / 22.4 |
| CVE-2018-3760 | 812 (86) | 189 (18) | 128 (18) | 100,000 | 50,000 | 1.8 / 2.1 |
| CVE-2019-5418 | 826 (84) | 192 (18) | 132 (18) | 100,000 | 50,000 | 2.5 / 3.0 |
| CVE-2020-9484 | 825 (84) | 192 (18) | 132 (18) | 100,000 | 50,000 | 3.5 / 4.5 |
| CWE-89-SQL-injection | 826 (84) | 192 (18) | 132 (18) | 100,000 | 50,000 | 9.7 / 12.9 |
| PHP_CWE-434 | 824 (82) | 191 (18) | 132 (18) | 100,000 | 50,000 | 2.7 / 3.9 |
| EPS_CWE-434 | 826 (85) | 192 (18) | 132 (18) | 100,000 | 50,000 | 1.5 / 2.1 |
| ZipSlip | 824 (82) | 191 (18) | 132 (18) | 100,000 | 50,000 | 2.5 / 3.9 |
| CVE-2017-12635_6 | 818 (83) | 189 (18) | 131 (18) | 100,000 | 50,000 | 33.5 / 43.9 |
| CVE-2020-13942 | 822 (82) | 192 (18) | 131 (18) | 100,000 | 50,000 | 2.0 / 3.1 |
| CVE-2020-23839 | 826 (84) | 189 (18) | 132 (18) | 100,000 | 36,911 | 2.7 / 3.4 |
| Juice-Shop | 827 (85) | 192 (18) | 132 (18) | 100,000 | 50,000 | 3.6 / 4.8 |

Pooled over all 15 scenarios (the Seen (all) training set): 12,356 training
recordings (1,269 with attacks) and 1,286,586 training windows (11.4%
malicious), split almost evenly across the three window lengths; 609,456
validation windows (9.8% malicious). The vocabulary is built from training
windows only: 116–119 distinct calls for the pooled conditions and 15–84 for
single scenarios. Calls unseen in training are at most 0.0013% of any run's
test calls. Windows available
before capping and per-length counts are in
[results_summary/results.md](results_summary/results.md).

## Models

Both models read a padded window of call IDs and output one logit; P(malicious)
is its sigmoid. They have the same embedding size and almost the same number of
parameters, so differences come from recurrence versus attention.

```mermaid
flowchart LR
    W["Window of 50 / 100 / 200<br/>system-call names"] --> T["Token IDs<br/>(pad = 0, unk = 1)"]
    T --> E["Embedding<br/>V × 128"]
    subgraph LSTM
        E --> L["2-layer LSTM<br/>hidden 128, dropout 0.2<br/>(packed: padding skipped)"]
        L --> H1["Last hidden state<br/>of top layer"]
    end
    subgraph Transformer
        E --> P["+ sinusoidal<br/>position encoding"]
        P --> X["2 encoder layers<br/>4 heads, FF 256, dropout 0.2<br/>padding mask"]
        X --> H2["Masked mean pool"]
    end
    H1 --> O["Linear 128 → 1<br/>logit"]
    H2 --> O
    O --> S["σ(logit) ≥ τ ?<br/>malicious"]
```

**Parameter counts** (pooled vocabulary of V = 119 calls; computed by
`scripts/analyze_results.py` from the model classes):

| Module | LSTM | Transformer | Where the count comes from |
|---|---:|---:|---|
| Embedding | 15,232 | 15,232 | V × 128 |
| Sequence encoder | 264,192 | 264,960 | LSTM: 2 layers × 4 gates × (128 × (128 + 128) + 2 × 128 biases) = 2 × 132,096. Transformer: 2 layers × (attention in/out projections 66,048 + feed-forward 128→256→128 65,920 + two LayerNorms 512) = 2 × 132,480 |
| Output head | 129 | 129 | 128 weights + 1 bias |
| **Total** | **279,553** | **280,321** | single-scenario runs: 266k–275k (smaller vocabularies) |

**Next-call variants** (see [Improving held-out detection](#improving-held-out-detection)).
The same two encoders, with the same sizes, are also trained as language models
over system calls. The input is shifted right by one position (a start token
comes first), the LSTM runs left to right and the Transformer uses a causal
mask, so the prediction at position t sees only calls 0 … t−1. A linear head
outputs a distribution over the target's benign vocabulary (15–64 calls), and
a window's anomaly score is its mean negative log-likelihood per call. Calls that
never occur in the target's benign training windows map to `<unk>`, which is in
the output softmax but never a training target, so its probability is small but
non-zero and an unseen call adds a large but finite negative log-likelihood (no
clipping). These models have 268k–282k parameters.

## Training and hyperparameters

| Setting | Value |
|---|---|
| Loss | class-weighted binary cross-entropy (weights from the training class ratio) |
| Optimizer | Adam, batch size 256, no weight decay |
| Learning rate | LSTM 1e-3, Transformer 3e-4 (see below) |
| Epochs | at most 20; early stopping with patience 3 on validation loss; the weights from the best epoch are kept |
| Embedding / hidden size | 128 / 128 (LSTM), 128 / FF 256, 4 heads (Transformer) |
| Layers, dropout | 2, 0.2 |
| Threshold τ | the value maximizing F1 on the condition's allowed validation data (never the target's test data, and never the target at all for Held-out) |
| Hardware | one GTX 1660 Ti (6 GB), PyTorch 2.9.1 + CUDA 12.6; about 83 GPU-hours for the 90 runs |

**Hyperparameter tuning.** Architecture sizes were fixed in the proposal and not
tuned. The only tuned value is the Transformer's learning rate: at the shared
rate of 1e-3 its training loss stopped improving after the first epoch, so we
compared 1e-3, 3e-4 and 1e-4 on a reduced pooled sample (20k training and 10k
validation windows per scenario, 6 epochs) using **validation loss only**.
3e-4 gave the lowest validation loss (0.326, against 0.329 for 1e-4 and 0.332 for
1e-3); the LSTM at 1e-3 reached 0.321 on the same sample. No test data was used
for any choice. `training.lr_by_model` in [configs/default.yaml](configs/default.yaml)
records the override.

**Training curves.** Pooled runs reach their best validation loss between
epochs 4 and 17 and then flatten; only two of the 90 runs reached the 20-epoch
cap, and both had their best epoch at 17–18. The
Transformer's validation loss stays slightly above the LSTM's in every pooled
run.

![Seen (all) training and validation loss](figures/loss_seen_all.png)

Per-target curves: [Held-out](figures/loss_held_out.png) and
[Seen](figures/loss_seen.png).

## Results

Each Seen (all) model is trained once and evaluated on every target's test
windows (the training data does not depend on the target). The LSTM's Seen (all)
runs began before this reuse was added, and runs that resumed after an
interruption ended at slightly different weights (best validation loss
0.2999–0.3030), so three LSTM Seen (all) models exist; see
[docs/gpu_setup.md](docs/gpu_setup.md#troubleshooting).

### Overall (mean over the 15 target scenarios)

| Model | Condition | AUROC | AUPRC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|---|
| LSTM | Seen | 0.715 | 0.395 | 0.399 | 0.477 | 0.414 | 0.084 |
| LSTM | Seen (all) | 0.716 | 0.400 | 0.366 | 0.856 | 0.317 | 0.019 |
| LSTM | Held-out | 0.624 | 0.263 | 0.076 | 0.413 | 0.068 | 0.002 |
| Transformer | Seen | 0.717 | 0.385 | 0.391 | 0.464 | 0.420 | 0.100 |
| Transformer | Seen (all) | 0.698 | 0.371 | 0.326 | 0.775 | 0.284 | 0.021 |
| Transformer | Held-out | 0.600 | 0.228 | 0.073 | 0.471 | 0.066 | 0.002 |

AUROC and AUPRC do not depend on the threshold and are the main comparison. F1,
precision, recall and FPR use τ chosen on validation data, so they also show
whether a threshold learned on known attacks still works on an unknown one.

### Test AUROC per target

| Target | LSTM Seen | LSTM Seen (all) | LSTM Held-out | Transformer Seen | Transformer Seen (all) | Transformer Held-out |
|---|---|---|---|---|---|---|
| Bruteforce_CWE-307 | 0.891 | 0.903 | 0.856 | 0.900 | 0.900 | 0.837 |
| CVE-2012-2122 | 0.943 | 0.938 | 0.839 | 0.949 | 0.937 | 0.849 |
| CVE-2014-0160 | 0.672 | 0.681 | 0.511 | 0.719 | 0.655 | 0.520 |
| CVE-2017-7529 | 0.971 | 0.973 | 0.888 | 0.965 | 0.965 | 0.575 |
| CVE-2018-3760 | 0.643 | 0.642 | 0.558 | 0.615 | 0.624 | 0.555 |
| CVE-2019-5418 | 0.598 | 0.577 | 0.516 | 0.561 | 0.527 | 0.490 |
| CVE-2020-9484 | 0.543 | 0.555 | 0.552 | 0.594 | 0.549 | 0.542 |
| CWE-89-SQL-injection | 0.770 | 0.772 | 0.545 | 0.764 | 0.744 | 0.572 |
| PHP_CWE-434 | 0.623 | 0.616 | 0.558 | 0.612 | 0.581 | 0.543 |
| EPS_CWE-434 | 0.515 | 0.519 | 0.494 | 0.505 | 0.500 | 0.494 |
| ZipSlip | 0.545 | 0.563 | 0.499 | 0.540 | 0.525 | 0.504 |
| CVE-2017-12635_6 | 0.944 | 0.944 | 0.944 | 0.943 | 0.944 | 0.944 |
| CVE-2020-13942 | 0.650 | 0.617 | 0.520 | 0.663 | 0.608 | 0.519 |
| CVE-2020-23839 | 0.940 | 0.942 | 0.579 | 0.925 | 0.911 | 0.558 |
| Juice-Shop | 0.483 | 0.496 | 0.504 | 0.498 | 0.503 | 0.494 |

AUPRC, F1 and FPR per target are in [results_summary/results.md](results_summary/results.md).

### Generalization gaps

Mean over targets of (first condition − second condition); "higher in" counts
targets where the first condition scores higher / lower; two-sided sign test.

| Model | Metric | Seen − Held-out | Seen (all) − Held-out | Seen − Seen (all) |
|---|---|---|---|---|
| LSTM | AUROC | +0.091 (13/2, p = 0.007) | +0.092 (14/1, p = 0.001) | −0.000 (5/10, p = 0.30) |
| LSTM | AUPRC | +0.132 (13/2, p = 0.007) | +0.137 (13/2, p = 0.007) | −0.006 (3/12, p = 0.035) |
| LSTM | F1 | +0.323 (15/0, p < 0.001) | +0.290 (14/0, p < 0.001) | +0.032 (12/3, p = 0.035) |
| Transformer | AUROC | +0.117 (14/1, p = 0.001) | +0.099 (15/0, p < 0.001) | +0.019 (10/5, p = 0.30) |
| Transformer | AUPRC | +0.157 (13/2, p = 0.007) | +0.143 (14/1, p = 0.001) | +0.014 (10/5, p = 0.30) |
| Transformer | F1 | +0.318 (15/0, p < 0.001) | +0.253 (13/0, p < 0.001) | +0.065 (15/0, p < 0.001) |

![AUROC gap per target](figures/auroc_gap.png)

### Run-to-run variance

Each configuration was trained once, but the three LSTM Seen (all) models were
trained on identical data with identical settings, so evaluating all three on
every target shows how much results move between training runs
([results_summary/variance_lstm.md](results_summary/variance_lstm.md)). Each
model first reproduced its original runs' saved predictions exactly. Across
the 15 targets, AUROC differs between the three models by 0.009 on average and
by at most 0.022 (CVE-2014-0160); mean AUROC over targets is 0.713–0.718.
The Seen (all) − Held-out gap (mean 0.092) is about ten times the average
between-run spread, and is larger than it for 12 targets (only slightly for
EPS_CWE-434: 0.025 against 0.017). For
CVE-2020-9484, CVE-2017-12635_6 and Juice-Shop the gap (≤ 0.008) is within
run-to-run noise. Differences of about 0.02 or less, such as the LSTM's
Seen (all) lead over the Transformer (0.018) or Seen versus Seen (all), are of
the same size as this spread. The models differ only because some runs resumed
from a checkpoint, not by random seed, so true seed-to-seed variation is
probably larger.

### LSTM vs Transformer

Paired by target (Transformer − LSTM): Seen AUROC +0.001 (Transformer better on
6 of 15, p = 0.61); Seen (all) −0.018 (1 of 15, p = 0.001); Held-out −0.024
(6 of 15, p = 0.61). The architectures differ clearly only in the pooled seen
condition, where the LSTM is ahead.

### Baselines

Two non-deep baselines were run on exactly the same test windows as the neural
models (each run checks its windows against the neural runs' saved
predictions):

- **Bag-of-calls logistic regression.** Each window becomes the frequency of
  each system call in it (order discarded), and a class-balanced L2 logistic
  regression is trained in the same Seen, Seen (all) and Held-out conditions,
  on the same windows, with τ chosen the same way as for the neural models. It
  tests whether call *order* and learned representations add anything over
  call *counts*.
- **STIDE** (Hofmeyr et al., 1998) stores every length-n call sequence in the
  target's benign training recordings and scores a test window by the fraction
  of its n-grams never seen there. It never sees an attack, so it is a
  held-out detector by construction, and it uses less data than our Held-out
  condition (the target's benign recordings only, no other scenarios). We ran
  n = 3, 6 and 10; n = 6 is the classic setting.

| Method | Condition | AUROC | AUPRC | F1 | FPR |
|---|---|---|---|---|---|
| LSTM | Seen | 0.715 | 0.395 | 0.399 | 0.084 |
| Transformer | Seen | 0.717 | 0.385 | 0.391 | 0.100 |
| LogReg | Seen | 0.699 | 0.328 | 0.345 | 0.147 |
| LSTM | Seen (all) | 0.716 | 0.400 | 0.366 | 0.019 |
| Transformer | Seen (all) | 0.698 | 0.371 | 0.326 | 0.021 |
| LogReg | Seen (all) | 0.635 | 0.247 | 0.159 | 0.034 |
| LSTM | Held-out | 0.624 | 0.263 | 0.076 | 0.002 |
| Transformer | Held-out | 0.600 | 0.228 | 0.073 | 0.002 |
| LogReg | Held-out | 0.620 | 0.246 | 0.012 | 0.002 |
| STIDE n = 3 | Held-out | 0.626 | 0.304 | 0.304 | 0.003 |
| STIDE n = 6 | Held-out | 0.633 | 0.313 | 0.326 | 0.007 |
| STIDE n = 10 | Held-out | 0.644 | 0.329 | 0.340 | 0.009 |

Held-out test AUROC per target:

| Target | STIDE n = 3 | STIDE n = 6 | STIDE n = 10 | LogReg | LSTM | Transformer |
|---|---|---|---|---|---|---|
| Bruteforce_CWE-307 | 0.842 | 0.850 | 0.852 | 0.831 | 0.856 | 0.837 |
| CVE-2012-2122 | 0.838 | 0.838 | 0.837 | 0.858 | 0.839 | 0.849 |
| CVE-2014-0160 | 0.554 | 0.556 | 0.559 | 0.560 | 0.511 | 0.520 |
| CVE-2017-7529 | 0.959 | 0.959 | 0.960 | 0.887 | 0.888 | 0.575 |
| CVE-2018-3760 | 0.513 | 0.521 | 0.523 | 0.530 | 0.558 | 0.555 |
| CVE-2019-5418 | 0.500 | 0.497 | 0.485 | 0.532 | 0.516 | 0.490 |
| CVE-2020-9484 | 0.514 | 0.522 | 0.526 | 0.525 | 0.552 | 0.542 |
| CWE-89-SQL-injection | 0.514 | 0.557 | 0.562 | 0.519 | 0.545 | 0.572 |
| PHP_CWE-434 | 0.531 | 0.534 | 0.536 | 0.502 | 0.558 | 0.543 |
| EPS_CWE-434 | 0.506 | 0.506 | 0.507 | 0.501 | 0.494 | 0.494 |
| ZipSlip | 0.526 | 0.531 | 0.539 | 0.491 | 0.499 | 0.504 |
| CVE-2017-12635_6 | 0.944 | 0.944 | 0.944 | 0.944 | 0.944 | 0.944 |
| CVE-2020-13942 | 0.502 | 0.505 | 0.507 | 0.540 | 0.520 | 0.519 |
| CVE-2020-23839 | 0.642 | 0.681 | 0.826 | 0.585 | 0.579 | 0.558 |
| Juice-Shop | 0.500 | 0.499 | 0.501 | 0.502 | 0.504 | 0.494 |

#### Logistic regression on call counts

![Neural models vs logistic regression per target](figures/logreg_vs_neural.png)

Paired by target (logistic regression − neural model, AUROC):

| Condition | vs LSTM | vs Transformer |
|---|---|---|
| Seen | −0.017 (LogReg higher on 3 of 15, p = 0.035) | −0.018 (5 of 15, p = 0.30) |
| Seen (all) | −0.080 (1 of 15, p = 0.001) | −0.063 (3 of 15, p = 0.035) |
| Held-out | −0.004 (6 of 15, p = 0.61) | +0.021 (8 of 15, p = 1.0) |

- **Single scenario:** counting calls gets close to the deep models
  (0.699 against 0.715–0.717).
- **All 15 scenarios pooled:** the deep models are clearly better. The
  logistic regression drops from 0.699 (Seen) to 0.635 (Seen (all)) because one
  linear rule over call counts cannot fit 15 different attacks at once, while
  the LSTM and Transformer score the same with pooled and single-scenario
  training. This is where the extra capacity of the deep models pays off.
- **Held out:** all three are the same (0.600–0.624), and they succeed and
  fail on the same targets. Whatever the deep models learn beyond call counts
  helps only with attacks they have seen.
- The logistic regression's held-out F1 is even lower (0.012) because the same
  τ problem (a threshold tuned on other scenarios' attacks) is worse for it.

#### STIDE

![STIDE vs Held-out AUROC per target](figures/stide_vs_held_out.png)

Paired by target, STIDE (n = 6) minus the Held-out models: AUROC +0.009
against the LSTM (STIDE higher on 7 of 15, p = 1.0) and +0.034 against the
Transformer (9 of 15, p = 0.61); AUPRC +0.050 (11 of 15, p = 0.12) and +0.085
(12 of 15, p = 0.035). Against Seen (all), STIDE is lower by 0.065–0.082
AUROC (on 13–14 of 15 targets, p ≤ 0.007).

- **Mostly the same targets are detectable.** STIDE is well above chance on
  the four targets where the held-out models transfer (Bruteforce,
  CVE-2012-2122, CVE-2017-7529, CouchDB), plus CVE-2020-23839 (below), and
  near chance on all the others.
- **STIDE is clearly ahead on two targets.** CVE-2017-7529 (0.959 against
  0.888 and 0.575) and CVE-2020-23839, where longer n-grams help a lot (0.642
  at n = 3, 0.826 at n = 10, against 0.579 and 0.558 held out). It also has
  higher AUPRC for Bruteforce (0.745 against 0.561 and 0.540).
- **F1 is not directly comparable.** STIDE's τ keeps the false-positive rate on
  the target's own benign validation windows at or below 1%, while the neural
  τ is chosen for F1 on other scenarios' attacks. STIDE's higher F1 (0.33
  against 0.08) mostly reflects this: a threshold set from benign data alone
  avoids the over-high τ described under [Errors](#errors-at-the-chosen-threshold).

All baseline tables (including AUPRC per target and every sign test) are in
[results_summary/results.md](results_summary/results.md).

### Improving held-out detection

The baselines point to two separate problems with the held-out classifiers:
the threshold (τ tuned on other scenarios' attacks sits too high) and the
ranking itself (no better than counting calls). We tried one fix for each.
Neither uses the target's attacks or its test data.

**1. Threshold from benign data (no retraining).** In the Held-out condition
the target's benign *validation* recordings are unused, so we can rescore the
existing held-out models on them and set τ to the lowest score that keeps
their false-positive rate at or below 1%, the same rule STIDE uses
([scripts/benign_threshold.py](scripts/benign_threshold.py)). Each run's
recomputed test scores were checked against its saved predictions.

**2. Next-call prediction.** The LSTM and Transformer are retrained on the
target's benign training windows only, to predict each next call (see
[Models](#models)), with the classifiers' optimizer, batch size, learning
rates, epoch limit and early stopping unchanged, and τ set as in fix 1
([scripts/run_nextcall.py](scripts/run_nextcall.py)). Like STIDE they never
see an attack, and they use less data than the Held-out classifiers (no other
scenarios). The 30 runs took about 6.5 GPU-hours.

| Method (Held-out) | AUROC | AUPRC | F1 | Precision | Recall | FPR | Targets with no detections |
|---|---|---|---|---|---|---|---|
| LSTM classifier | 0.624 | 0.263 | 0.076 | 0.413 | 0.068 | 0.002 | 8 |
| Transformer classifier | 0.600 | 0.228 | 0.073 | 0.471 | 0.066 | 0.002 | 7 |
| LSTM classifier, benign τ | 0.624 | 0.263 | 0.152 | 0.336 | 0.121 | 0.009 | 0 |
| Transformer classifier, benign τ | 0.600 | 0.228 | 0.160 | 0.268 | 0.134 | 0.010 | 1 |
| STIDE n = 6 | 0.633 | 0.313 | 0.326 | 0.572 | 0.272 | 0.007 | 0 |
| **Next-call LSTM** | **0.660** | **0.314** | 0.282 | 0.378 | 0.249 | 0.011 | 0 |
| **Next-call Transformer** | **0.659** | **0.312** | 0.281 | 0.369 | 0.250 | 0.011 | 0 |

![Next-call models vs the held-out classifiers and STIDE](figures/nextcall_vs_held_out.png)

Paired by target (next-call model − comparison):

| Compared with | Next-call LSTM, AUROC | Next-call Transformer, AUROC | AUPRC (LSTM / Transformer) | F1 (LSTM / Transformer) |
|---|---|---|---|---|
| Same-architecture classifier, Held-out | +0.036 (11 of 15, p = 0.12) | +0.060 (12 of 15, p = 0.035) | +0.051 / +0.084 (13 of 15, p = 0.007) | +0.207 / +0.208 (14 of 15, p = 0.001) |
| STIDE n = 6 | +0.027 (14 of 15, p = 0.001) | +0.026 (14 of 15, p = 0.001) | +0.001 / −0.001 (p ≥ 0.30) | −0.043 / −0.044 (7 of 15, p = 1.0) |
| LogReg, Held-out | +0.040 (11 of 15, p = 0.12) | +0.039 (11 of 15, p = 0.12) | +0.068 / +0.065 (11 of 15, p = 0.12) | +0.270 / +0.269 (14 of 15, p = 0.001) |
| Same-architecture classifier, Seen (all) | −0.056 (1 of 15, p = 0.001) | −0.039 (4 of 15, p = 0.12) | −0.086 / −0.059 (2 of 15, p = 0.007) | −0.084 / −0.045 (6–7 of 15, p ≥ 0.61) |

The F1 comparisons with the classifiers and LogReg also reflect the different
threshold rule (benign 1% FPR against F1 on other scenarios' attacks); the
comparison with STIDE uses the same rule.

- **The benign threshold fixes most of the "no detections" problem but not
  the ranking.** Every held-out target except one now gets some detections,
  at about the intended 1% false-positive rate, and F1 doubles. The largest
  gains are where the ranking was already good but τ was too high:
  CVE-2012-2122 with the Transformer (F1 0.004 → 0.806) and CVE-2017-7529
  with the LSTM (0.000 → 0.601). F1 stays well below STIDE's, because AUROC
  does not change.
- **Next-call prediction is the best held-out detector we have.** It beats
  STIDE, which uses the same benign data, on 14 of 15 targets, though by small
  margins (mean +0.026; it is also above STIDE n = 10's 0.644). The largest
  per-target gains are where STIDE already did well and the classifiers did
  not: CVE-2017-7529 (0.966–0.968 against 0.575–0.888 for the classifiers)
  and CVE-2020-23839 (0.881–0.891, above STIDE's 0.826 even at n = 10), the
  target where call order matters.
- **The LSTM and Transformer behave the same as next-call models** (mean
  AUROC 0.660 vs 0.659, per-target differences of at most 0.010), so the
  architecture gap in the CVE-2017-7529 classifiers came from what they
  learned from the other scenarios, not from the encoder.
- **Still little help on the hard targets.** The ten targets where every
  method is near chance stay near chance (0.49–0.62), and CVE-2018-3760 drops
  just below 0.5. Seen (all) is still better on average: clearly so for the
  LSTM (next-call lower on 14 of 15 targets, p = 0.001), but not significantly
  for the Transformer (lower on 11 of 15, p = 0.12).
- **F1 is similar to STIDE's** (0.28 against 0.33; next-call higher on 7 of
  15 targets, p = 1.0). STIDE is clearly ahead on CWE-89-SQL-injection,
  ZipSlip, CVE-2014-0160 and CVE-2020-23839, where its n-gram score puts more
  attack windows above the 1% benign cut.

We also tried two follow-ups after seeing these results. Neither changed the
conclusions above.

**Training length.** 12 of 15 LSTM and 11 of 15 Transformer next-call runs
had their best validation loss at the 20-epoch limit. We retrained the
Transformer with up to 40 epochs (same patience) and stopped after 13 of 15
targets: validation loss kept falling (best epochs 36–40), but test AUROC
changed by +0.001 on average (10 targets up, 3 down, all within 0.008). Better
next-call prediction did not mean better detection.

**Window scores that weight surprising calls more**
([scripts/rescore_nextcall.py](scripts/rescore_nextcall.py)). The mean NLL
can hide a few unusual calls in a long window, so we rescored the saved models
(no retraining) with five rules fixed in advance: mean NLL, mean NLL of the
worst 10% of calls, the single worst call, and the fraction of calls that were
not the model's top 1 or top 3 prediction. To keep the choice independent of
each target's test labels, each target used the rule with the best mean AUROC
on the other 14 targets. That picked the mean for 14 (LSTM) and 12
(Transformer) of the 15 targets, so the rescored models are the same as the
originals (AUROC 0.659 / 0.658). Mean AUROC per rule:

| Rule | mean | worst 10% | worst call | top-1 miss | top-3 miss |
|---|---|---|---|---|---|
| Next-call LSTM | 0.660 | 0.659 | 0.652 | 0.651 | 0.641 |
| Next-call Transformer | 0.659 | 0.659 | 0.652 | 0.647 | 0.640 |

The worst-call rule has a higher mean F1 (0.33 for both models, against 0.28
for the mean and 0.33 for STIDE), but we only saw this on the test set after
choosing rules by AUROC, so we do not count it as a result.

### Window length

![Mean AUROC by window length](figures/auroc_by_length.png)

Longer windows help a little when the attack was seen (mean AUROC +0.01–0.02
from 50 to 100 calls) and not at all when it was held out.

### Errors at the chosen threshold

| Model | Condition | Pooled FPR | Pooled FNR | Targets with no detections |
|---|---|---|---|---|
| LSTM | Seen | 0.105 | 0.300 | 0 |
| LSTM | Seen (all) | 0.006 | 0.321 | 1 |
| LSTM | Held-out | 0.001 | 0.719 | 8 |
| Transformer | Seen | 0.125 | 0.290 | 0 |
| Transformer | Seen (all) | 0.007 | 0.332 | 2 |
| Transformer | Held-out | 0.002 | 0.719 | 7 |

Held-out errors are almost all false negatives: τ, tuned on the other
scenarios' attacks, sits around 0.89–0.95, and unseen attack windows rarely
score that high (setting τ from the target's benign windows instead
removes most of these misses; see
[Improving held-out detection](#improving-held-out-detection)). The single-scenario Seen runs have the most false alarms,
mostly in Juice-Shop (FPR 0.54–0.70) and CVE-2019-5418 (0.28–0.44), where the
small validation sets give an unstable threshold.

![Score distributions, Seen (all) vs Held-out](figures/score_distributions.png)

The score histograms show both failure modes. For CVE-2012-2122 the held-out
model still separates the classes (AUROC 0.85) but many attack windows score
just under τ. For Bruteforce the attack windows move from near 1 to a broad
low range, so ranking survives (AUROC 0.84) but no threshold from other
scenarios catches them. For ZipSlip both classes collapse to the same low score.

## Examples of successful and unsuccessful predictions

[results_summary/examples.md](results_summary/examples.md) lists, for each
target, decoded test windows that were detected without the attack in
training, missed only when held out, missed in every condition, and false
alarms, with every model's probability for the same window. It also measures how
different benign and malicious test windows are as bags of calls (total
variation distance between their call-frequency distributions). Some examples
(`call×n` = n repeats):

- **Detected without training on the attack (CVE-2012-2122).** A 34-call
  MySQL window in which a connection thread sets socket options, exchanges a
  few reads and writes, then ends with `shutdown close madvise exit procexit`
  (twice) scored 0.978 with the held-out Transformer, above its τ of 0.916.
  `shutdown` and `procexit` are each 1.4% of this scenario's malicious calls
  and almost absent (0.0%) from its benign calls. The held-out LSTM missed the
  same window (0.039).
- **Missed only when held out (CVE-2017-7529).** A 100-call nginx window
  repeating `epoll_wait accept epoll_ctl epoll_wait recvfrom stat open fstat
  writev sendfile write×2 close×2` scored 1.000 with both Seen models and
  0.002–0.011 held out. Benign request handling uses the same calls, but at
  different rates (`stat` is 6.3% of malicious calls against 0.2% of benign
  calls), which the models only learn from this attack's own recordings.
- **Missed in every condition (CVE-2014-0160).** Heartbleed reads memory
  through ordinary TLS request handling. Its malicious windows have almost the
  same call mix as benign ones (TV distance 0.016; only Juice-Shop, at 0.007,
  is lower), so no condition detects them reliably: a 200-call malicious
  window scored 0.01–0.43 in every run.

## Interpretation

**Does the evidence support our hypothesis?** We expected the models to detect
held-out attacks much worse than seen ones, that is, to rely largely on the
specific attacks in their training data. The results support this. AUROC drops
for 14–15 of 15 targets when the target's attacks are withheld, and because Seen
and Seen (all) score alike, the drop is most consistent with losing the target's
own attack examples, although training-set size and composition also differ
(see [Limitations](#limitations)). On our data, the usual seen-attack protocol
would report about 0.7 AUROC for detectors that are close to chance on most
unseen attacks. With a threshold tuned on known attacks, the held-out models
catch under 30% of malicious windows overall and none at all for 7–8 targets.

The models are not purely memorizing, though. Held-out AUROC is clearly above
chance for 3–4 targets, and those are exactly the attacks whose malicious
windows differ most from benign activity by call mix: CVE-2017-12635_6 (TV
distance 0.886), Bruteforce (0.255), CVE-2017-7529 (0.248) and CVE-2012-2122
(0.172). Across all 15 targets, TV distance and held-out AUROC have a Spearman
rank correlation of 0.93 (LSTM) and 0.84 (Transformer). Where an attack looks
like normal activity at the level of call frequencies (TV distance below 0.11
for the other 11 targets), the held-out classifiers transfer almost nothing.
Attacks that work through ordinary request handling, such as Heartbleed, or
that differ from benign traffic mainly in their arguments, such as SQL
injection and path traversal, are close to invisible with call names alone.
This suggests that what carries
over to unseen attacks is mostly *which calls occur and how often*, not their
order. The logistic regression on call counts confirms it: held out, it
matches both deep models (0.620 against 0.624 and 0.600, no significant
per-target difference), while with the attacks in training the deep models are well ahead of it.

The STIDE baseline points the same way. A detector that has never seen any attack,
and has only the target's benign recordings, matches the held-out models on
AUROC and has higher AUPRC (significantly so only against the Transformer).
So for an unseen attack, the attacks of the other 14 scenarios add
essentially nothing over knowing what the target application normally does;
the supervised models' advantage (about 0.07–0.08 AUROC over STIDE) appears
only when the target's own attacks are in training.
The one target where STIDE improves strongly with longer n-grams
(CVE-2020-23839, 0.64 → 0.83 from n = 3 to 10) is a case where call *order*
does carry signal that the held-out models do not pick up.

The next-call models show that deep sequence models *can* use that signal
on unseen attacks, if they are trained for it. Learning to predict the
target's normal call sequence, with no attacks at all, beats both supervised
training on 14 other scenarios' attacks and STIDE's exact n-gram matching,
and the gain is largest on CVE-2020-23839, the target where order matters. So
the held-out classifiers' weakness is partly the objective: a classifier
trained to separate known attacks from benign windows learns features of
those attacks, which mostly do not carry over. Modelling normal behaviour
does better on unseen attacks, but the improvement is modest (about +0.03
AUROC over STIDE) and it does not reach the supervised models' accuracy on
attacks they were trained on. This agrees with earlier findings that
supervised intrusion detectors generalize poorly beyond their training attacks
(Sommer and Paxson, 2010; Layeghy et al., 2022). By contrast, we found no
evidence that attention generalizes differently from recurrence, matching
Fournier et al. (2023).

**Unexpected results.**

- **CVE-2017-12635_6 (CouchDB) scores 0.944 in every condition**, with nearly
  identical confusion counts. 91% of its malicious calls are `close` (against
  2.4% of benign calls): most malicious windows are nothing but repeated
  `close` calls (for example `close×100`), and every model, including the
  held-out ones, gives these a probability near 1. Every model also flags the
  same ~680 benign windows; the highest-scoring one is itself a pure `close`
  run (`close×200`), and the missed malicious windows we inspected mix `close`
  with other calls. We did not check why the held-out models also score pure `close`
  windows so highly; one possibility is that similar runs appear in other
  scenarios' attack windows. This is not useful transfer, and it inflates the
  held-out means: without CouchDB they fall to 0.601 (LSTM) and 0.575
  (Transformer).
- **Juice-Shop is at chance even when seen** (AUROC 0.48–0.50). Its malicious
  and benign windows have the most similar call mix of all targets (TV
  distance 0.007). The scenario has a single attack timestamp for a
  multi-stage attack, so a likely reason is that many windows labelled
  malicious are ordinary web-server activity after the first exploit step
  (label noise from the recording-level timing policy).
- **The Transformer held-out on CVE-2017-7529 scores 0.575 against the LSTM's
  0.888**, the largest model difference. It is a single run per model, so we do
  not read a general architecture effect into it.
- **Held-out τ is very high (0.89–0.95)** because pooled validation data
  contains strongly separable attacks; the F1-optimal threshold therefore sits
  above the scores of harder, unseen attacks. Threshold choice, not only
  ranking, is a major part of the generalization problem. In deployment, τ
  should come from the protected host's normal activity, not from known
  attacks.

## Limitations

- **What "unknown" means here.** Held-out keeps the target's benign recordings
  in training, and all 15 scenarios were recorded with the same tooling in
  containers, so a held-out attack runs against an application and environment
  the model has already seen. Results say little about zero-day attacks or
  noisier production hosts; testing on a second dataset or on applications
  absent from training would measure this.
- **Labels and input representation.** All calls after the first exploit
  timestamp in an attack recording are labelled malicious, including benign
  background activity in the same recording, which can make an attack easier or
  harder to separate. The models see only call names, so attacks that differ
  mainly in their arguments (file paths, buffer contents) are close to
  invisible. Adding arguments or file paths as tokens, or labelling per thread,
  would address both.
- **Statistical power and scale.** Seen (all) is a closer control for access to
  the target's attacks, but its training-set size and validation composition
  still differ from Held-out. We have one run per configuration (the three
  LSTM Seen (all) models differ by up to 0.022 AUROC, likely a lower bound on
  seed-to-seed variation) and only about 18 attack recordings per test split,
  windows from the same recording are correlated, we do not correct for
  multiple comparisons, and the two next-call follow-ups were run after seeing
  the first next-call results. Differences of about 0.02 AUROC or less and
  p-values near 0.05 should not be over-interpreted; repeated seeds and
  recording-level metrics would address this.
- **Model size and tuning.** The models are small (about 280k parameters),
  capped at 200-call windows, trained on a sample of at most 100k windows per
  scenario, and only the Transformer's learning rate was tuned (on a reduced
  sample). Larger models or pretraining on benign traces could change both the
  absolute results and the LSTM–Transformer comparison.

## Ethical considerations

Our detectors make errors in both directions. False positives could flag
legitimate activity and disrupt services if alerts triggered automatic
responses, and false negatives (which dominate for unseen attacks in our
results) leave attacks undetected. Because accuracy on seen attacks overstates
protection against new ones, an organization that deploys such a detector on
the strength of benchmark results could wrongly relax other defences. Model
outputs should therefore only prompt further investigation, never serve as
evidence that an attack occurred or that a host is safe.

System-call recordings can contain sensitive data such as file paths,
process identifiers and request contents. We use only the public LID-DS-2021
dataset, whose benign users and attacks are simulated against containers, so no
real users' activity was recorded; we keep only system-call names, and the
repository contains no raw recordings. The same controlled setup limits what
the models and data can tell us about real hosts; see
[Limitations](#limitations). Finally, the work is dual-use: knowing which
attacks evade detection can help defenders but also attackers, so we report
aggregate behaviour (for example, call-frequency similarity) rather than
instructions for evading detection.

## Conclusion

We explored how well LSTM- and Transformer-based detectors can transfer to
novel attacks. Withholding the target's attacks lowered mean AUROC from 0.716
to 0.624 (LSTM) and from 0.698 to 0.600 (Transformer). As Seen and Seen (all)
performed similarly, the drop is most consistent with the absence of the
target's own attack examples from training. There was a high correlation
between held-out AUROC and the total variation distance between malicious and
benign call frequencies, implying a close relationship between system-call
usage and transfer capability. Whilst next-call models had the best held-out
AUROC (LSTM 0.660, Transformer 0.659), their performance was only slightly
better than STIDE. Setting the decision threshold from the target's benign
validation data (1% false-positive rate) roughly doubled held-out F1 (LSTM
0.076 to 0.152, Transformer 0.073 to 0.160). Taken together, these results
suggest that a detector's performance against seen attacks may provide an
inflated assessment of its utility for novel attacks. Further research into the
influence of multiple random seeds, system-call argument data and additional
data sources beyond controlled containers should be undertaken (see
[Limitations](#limitations)).

## Work distribution

- **Sebastian Sperneac**
  - Proposal: introduction, modelling and ethics sections.
  - Implemented the data pipeline and the full training setup.
  - Ran all experiments and wrote the analysis scripts, figures and results summary.
  - Implemented the next-call models and the benign-data threshold.
  - First full draft of the final report and README, final revisions.
- **Ryan Lin**
  - Implementation baseline: created the repository and the initial code structure (config, LSTM and Transformer models, training loop, metrics, experiment scripts, initial tests).
  - Baselines: implemented the STIDE and bag-of-calls logistic regression baselines, with tests and reproduction instructions.
  - Final report: rewrote the Discussion and Limitations sections, trimmed the Ethics section and fixed merge issues, final revisions.
- **Arman Hovhannisyan**
  - Proposal: wrote and later rewrote the abstract, added his author details and fixed the missing LID-DS reference.
  - Final report: wrote the Conclusion.
  - Reviewed and suggested edits in the final report and README.md.
- **Evan Tao**
  - Reviewed and suggested edits in the final report and README.md.

## Repository layout and reproduction

```
configs/default.yaml        all hyperparameters and paths
src/lidds_gen/
  data/                     torch-free pipeline
    recording.py            parse .zip recordings (.sc + .json), entry events after warm-up
    windows.py              per-thread, non-overlapping, variable-length windows + labels
    store.py                per-scenario .npz cache of windows
    splits.py               70/15/15 re-split of official test recordings; conditions
    vocab.py                vocabulary from training windows only, <pad>=0, <unk>=1
    experiment.py           assemble encoded train/val/test for one run, with window caps
    report.py               dataset summaries and recording manifests
  models/                   LSTMClassifier, TransformerClassifier (both return logits);
                            nextcall.py: next-call LSTM / Transformer (causal)
  training/                 dataset/collate, class-weighted BCE, early stopping, checkpoints;
                            nextcall.py: next-call training and window scoring
  evaluation/metrics.py     threshold selection (validation only), F1/AUROC/AUPRC/FPR, per length
scripts/
  prepare_data.py           raw dataset -> processed per-scenario caches
  run_experiment.py         one (model, condition, target) run
  run_all.py                full 2 x 3 x 15 grid (90 runs), resumable
  verify_results.py         identical test sets and no split leakage across all runs
  summarize_results.py      metric and gap CSVs
  analyze_results.py        tables in results_summary/ and figures in figures/
  export_examples.py        decoded example windows and call-frequency statistics
  variance_check.py         run-to-run variance from the distinct Seen (all) models
  run_stide.py              STIDE n-gram baseline on the same test windows
  run_logreg.py             bag-of-calls logistic regression baseline
  benign_threshold.py       re-threshold held-out models at 1% benign FPR on the target
  run_nextcall.py           benign-only next-call LSTM / Transformer per target
  rescore_nextcall.py       alternative window scores for the saved next-call models
  summarize_data.py, configure_storage.py, extract_scenarios.py, benchmark_gpu.py
tests/                      unit tests on synthetic recordings (pytest)
docs/                       reproduction and GPU setup guides
results_summary/            result tables (Markdown + CSV) and prediction examples
figures/                    plots used in this README and the report
final_report/               LaTeX source and PDF of the final report (NeurIPS 2026 template)
Proposal/                   LaTeX proposal (NeurIPS 2026 template)
```

Quick start (details in [docs/reproduction.md](docs/reproduction.md)):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,analysis]"
pytest
python scripts/prepare_data.py                                  # needs LID-DS-2021 in data/raw
python scripts/run_all.py --include-seen-control                # 90 runs
python scripts/verify_results.py --results-root results
python scripts/analyze_results.py --results-root results
```

Any config value can be overridden with `--set dotted.key=value`. The dataset,
processed caches, results and checkpoints are git-ignored; only summarized
results are committed.
