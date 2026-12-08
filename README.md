<h1 align="center">RuleReveal</h1>

<p align="center">
  <b>Deployment-Aware Diagnostic Benchmarks for Decision Agents</b><br>
  AAAI-27
</p>

<p align="center">
  Wichinpong Park Sinchaisri<sup>1</sup> &nbsp;·&nbsp;
  Nicholas Chen<sup>2</sup> &nbsp;·&nbsp;
  Jiaming Guan<sup>2</sup><br>
  <sub><sup>1</sup>Haas School of Business &nbsp;&nbsp; <sup>2</sup>Electrical Engineering and Computer Sciences<br>
  University of California, Berkeley</sub>
</p>

<p align="center">
  <img alt="AAAI-27" src="https://img.shields.io/badge/AAAI-2027-1f5fa8">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f"></a>
  <img alt="Python 3.12 to 3.14" src="https://img.shields.io/badge/python-3.12%E2%80%933.14-3776ab">
  <img alt="Runs on a laptop CPU" src="https://img.shields.io/badge/hardware-laptop%20CPU-6e6e6e">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-results">Main results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="post_review/camera_ready/schematic/fig_schematic.png" width="860"
       alt="The RuleReveal pipeline. Reference agents are run offline on a sample of deployment menus and on a candidate bank. A fixed suite of B menus is selected once, by greedy weighted pair coverage. Each later agent answers the suite; its signature is matched to the nearest reference signatures, and a novelty check decides whether to accept the prediction or abstain.">
</p>

This is the official repository of the AAAI-27 paper *RuleReveal:
Deployment-Aware Diagnostic Benchmarks for Decision Agents*. It holds the
code and the data: the complete pipeline that generates the paper's menu
banks, agent populations, experiment grid and deliverables, the preserved
language-model observations, and every analysis added for the camera-ready
version.

> **Paper.** To appear in the *Proceedings of the AAAI Conference on
> Artificial Intelligence* (AAAI-27). The extended version, which contains the
> Technical Supplement, will be linked here once it is on arXiv.

## Overview

A benchmark can give two decision agents the same score even when they make
different decisions, and such agents can behave very differently once
deployment conditions change. RuleReveal selects a **small, fixed set of
decision instances** ("menus") that keeps apart the agents that would behave
differently in a target deployment environment.

Given a finite reference library of agents, a bank of candidate menus and a
target deployment distribution, RuleReveal

1. measures, for every pair of reference agents, how differently the two act
   on deployment menus (their *deployment distance*);
2. weights each pair by that distance and greedily selects the menus that
   separate the most pair weight. The objective is monotone submodular, so
   greedy selection attains the tight 1 − 1/e approximation, while exact
   budgeted selection is NP-hard;
3. describes any later agent by its actions on the selected menus (its
   *response signature*), predicts its deployment regret from the nearest
   reference signatures, and abstains when the signature is far from the
   library (*novelty*).

The guarantee is for the reference library: agents with equal signatures are
within a known deployment distance of each other. For agents outside the
library, prediction and abstention are empirical; the paper proves that no
finite action signature can certify unrestricted unseen agents.

## Main results

Two domains (resource-constrained subset selection; batching and scheduling),
a reference library of 122 agents and one fixed bank of 500 candidate menus
per domain.

* **Design objective.** Eight RuleReveal menus remove more than 99.9% of the
  deployment-weighted ambiguity of the library in every setting. At eight
  menus under shifted deployment, random selection leaves 61.7 times (subset
  selection) and 112.3 times (scheduling) as much ambiguity as RuleReveal, and
  unweighted disagreement leaves 1.43 and 1.78 times as much. These are ratios
  on the quantity RuleReveal optimizes, not downstream benefit.
* **Held-out agents from families in the library.** Eight-menu action
  signatures predict mean deployment regret with mean absolute error 0.0025
  (subset selection) and 0.0012 (scheduling) under matched deployment, against
  about 0.10 for the library mean. Regret vectors on the same menus do as well
  (0.0027 and 0.0011).
* **The gain from deployment weighting is small.** When one predictor scores
  the eight-menu suites of seven selectors (table below), RuleReveal improves
  on unweighted selection only under shifted deployment and only for agents
  close to the library (margins 0.0017 and 0.0004). Under matched deployment
  no difference is resolved; once outside-family agents are included,
  unweighted disagreement has the lower error in all four cells; and at
  sixteen menus it is lower in three of four represented-family cells.
* **Prediction depends on library coverage.** Removing the threshold-rule or
  the linear-utility family from the library raises the error on that family
  from at most 0.003 to between 0.02 and 0.19.
* **Novelty is a warning signal, not a certificate.** Signature novelty is
  associated with larger prediction error, and the calibrated thresholds
  abstain on 38% to 93% of the external agents (independently built
  optimization algorithms and language-model agents).

Held-out error by selector at eight menus: mean absolute error in mean
deployment regret, ×10⁻³, with each selector's menus scored by the same
nearest-action-signature predictor. Bold marks the lowest error in each column
of a block.

| Selector | Subset, matched | Subset, shifted | Scheduling, matched | Scheduling, shifted |
| :-- | --: | --: | --: | --: |
| *Represented-family test agents (56 / 55)* | | | | |
| RuleReveal | 2.51 | **2.70** | **1.17** | **1.01** |
| Unweighted disagreement | 2.64 | 4.45 | 1.34 | 1.37 |
| Score-profile coreset | **2.35** | 4.82 | 1.91 | 2.47 |
| Maximum average regret | 15.71 | 5.77 | 2.36 | 2.12 |
| *k*-center diversity | 13.82 | 7.04 | 1.33 | 1.26 |
| Facility location | 3.38 | 8.17 | 1.63 | 1.64 |
| Random (mean of 100) | 5.51 | 7.23 | 1.91 | 2.24 |
| *All test agents, with outside-family (60 / 61)* | | | | |
| RuleReveal | 12.91 | 16.55 | 19.15 | 26.12 |
| Unweighted disagreement | 11.86 | **14.67** | **15.43** | **19.41** |
| Score-profile coreset | **11.75** | 15.17 | 19.36 | 26.17 |
| Maximum average regret | 24.91 | 17.83 | 17.45 | 20.95 |
| *k*-center diversity | 20.97 | 18.14 | 18.70 | 23.43 |
| Facility location | 11.85 | 16.36 | 19.83 | 26.86 |
| Random (mean of 100) | 14.69 | 18.55 | 19.24 | 24.74 |

This is Table 1 of the paper. Its source is
[`post_review/camera_ready/table_bodies/main_cross_selector.tex`](post_review/camera_ready/table_bodies/main_cross_selector.tex),
written from
`post_review/selector_analyses/results/rebuttal_20261027/cross_selector_summary.csv`.

What happens when a family is missing from the library: mean absolute error on
the same test agents of that family, under matched deployment at eight menus,
in regret units. "Random" removes as many reference agents as the family has,
chosen at random (mean of ten draws); "Removed" excludes the family before the
suite is selected and the cutoff calibrated.

| Domain | Family | Test agents | Intact library | Random removal | Family removed |
| :-- | :-- | --: | --: | --: | --: |
| Subset | Threshold | 12 | .0027 | .0022 | .0217 |
| | Linear | 44 | .0024 | .0170 | .0683 |
| Scheduling | Threshold | 9 | .0001 | .0001 | .1898 |
| | Linear | 46 | .0014 | .0245 | .0550 |

This is Table 2 of the paper
([`main_family_removal.tex`](post_review/camera_ready/table_bodies/main_family_removal.tex)
in the same folder, written from
`post_review/family_library_analyses/N1/family_exclusion.csv`).

<p align="center">
  <img src="post_review/camera_ready/figure1/fig_efficiency.png" width="860"
       alt="Figure 1 of the paper. Panels A and B: residual ambiguity under shifted deployment weights falls as the suite grows from 1 to 16 menus, for random selection, unweighted selection and RuleReveal, in subset selection and in scheduling. Panel C: the ambiguity left by matched-weight selection divided by that left by shifted-weight selection, at 4, 8 and 16 menus, for both domains.">
</p>

**Figure 1.** Reference pairs left unresolved as the test budget grows, under
shifted deployment weights (A, B; lower is better), and the cost of selecting
with matched weights when the workload is shifted (C).

<p align="center">
  <img src="post_review/camera_ready/figure2/fig_outoflibrary.png" width="860"
       alt="Figure 2 of the paper. Panel A: for each population of agents, how many agents differ from the closest reference on 0 to 8 of the eight menus, with the calibrated cutoff and the number of agents accepted. Panel B: mean absolute error of the accepted agents against the share of agents accepted, for the external subset solvers, the external scheduling solvers and the language-model agents.">
</p>

**Figure 2.** Signature mismatches on the matched eight-menu suite by
population, with the calibrated cutoff (A), and prediction error as more
agents are accepted (B).

## Quick start

Requirements: macOS or Linux (on Windows, use WSL), CPython 3.12 to 3.14
(tested with 3.14.0), about 1 GB of disk, no GPU. Network access is needed
once, to install the pinned packages.

```bash
git clone https://github.com/bobalabx/rule-reveal-AAAI-2027.git
cd rule-reveal-AAAI-2027
bash setup_env.sh              # checks the Python version, creates .venv, installs the pins
source .venv/bin/activate
```

`setup_env.sh` ends with the line `environment ready: 3.14.0 2.3.5 2.3.3 1.16.3 1.9.0`
(Python, numpy, pandas, scipy and scikit-learn). If your system Python is not
3.12 to 3.14, one way to get the tested interpreter is
[uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.14.0
PYTHON="$(uv python find 3.14.0)" bash setup_env.sh
```

If you have the archive of this package instead of a clone, unpack it and
verify its members first with `shasum -a 256 -c SHA256SUMS`. That file is
written when the archive is built and is not tracked in Git.

### Rebuild the paper's tables and figures (seconds)

The result files behind the paper's tables and figures are shipped, so the
table bodies and the two figures can be rebuilt without regenerating anything:

```bash
cd post_review
python3 -I camera_ready/scripts/make_tables.py  . llm_invalid_rule out/
python3 -I camera_ready/scripts/make_tables2.py . llm_invalid_rule out/
python3 -I camera_ready/scripts/make_tables3.py selector_analyses/results/rebuttal_20261027 out/
python3 -I camera_ready/scripts/merge_cross.py out/
python3 -I camera_ready/scripts/draw_figures.py --out out/ \
    --efficiency-data camera_ready/figure1/fig_efficiency_source_data.json \
    --novelty-data camera_ready/figure2/fig_outoflibrary_source_data.json
```

The table files written to `out/` are byte-identical to
`camera_ready/table_bodies/`. The two figures are drawn with ReportLab (among
the pinned packages) in Arial. The script looks for Arial in its usual place
on macOS and Windows and for Liberation Sans on Linux; `--regular` and
`--bold` name other font files. With Arial, the drawing instructions of both
PDFs (their uncompressed page content) are byte for byte those of the figures
in the paper. The PDF files as a whole can differ between machines, because
the embedded font data and the compressed streams differ. To check that a
figure draws its source data, run
`python3 -I tools/check_figure_drawing.py fig1 out/fig_efficiency.pdf camera_ready/figure1/fig_efficiency_source_data.json`
(and the same with `fig2`; it needs PyMuPDF).

### Select a suite for your own agents

`setup_env.sh` installs the pipeline's Python package, imported as
`rulereveal`. The selector needs only the actions of your reference agents on
the candidate menus and on a sample of deployment menus:

```python
import numpy as np
from rulereveal.j2 import (compute_action_distance, build_pair_weights,
                           build_pair_index, build_menu_coverage)
from rulereveal.j3 import rulereveal_greedy

# actions[i, m] identifies the action that reference agent i chooses on menu m
rng = np.random.default_rng(0)                          # toy data: replace with your own
candidate_actions = rng.integers(0, 4, size=(12, 40))   # 12 agents on 40 candidate menus
deploy_actions = rng.integers(0, 4, size=(12, 200))     # the same agents on 200 deployment menus

L, M = deploy_actions.shape
nu = np.full(M, 1 / M)                                         # deployment weights, summing to 1
D = compute_action_distance(deploy_actions, nu)                # deployment distance of every pair
W = build_pair_weights(D, np.full(L, 1 / L), mode="graded")    # pair weight p_i p_j D_ij
pairs = build_pair_index(L)
suite = rulereveal_greedy(build_menu_coverage(candidate_actions),
                          [W[i, j] for i, j in pairs], budget=8, pairs=pairs)
print(suite.selected_menu_indices)                             # in the order they were chosen
```

Selection stops before the budget when no remaining menu adds coverage, as it
does on this toy data. The protocol of the paper's selector comparison (seven
selectors, nearest-signature prediction, the novelty cutoff) is in
`post_review/selector_analyses/analysis/selection.py` and `evaluator.py`.

### Regenerate everything from the seed

[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) is the authoritative command
sequence (sections 3 to 10). The dashboard offers the same steps as buttons;
both drive the same producers:

```bash
cd benchmark_pipeline
python scripts/serve_dashboard.py --port 8000 --no-previews
# open http://127.0.0.1:8000 and choose "Reproduce"
```

Measured on an 8-core laptop (Apple silicon, 16 GB RAM), with about 150 MB of
regenerated artifacts:

| Step | Approx. time |
| :-- | :-- |
| Environment setup (network required once) | 3 to 5 min |
| Seed generation, freeze and persist | ~6 min |
| Core Generated_Input, including learned-agent training and tie structure | ~20 min |
| Deployed and language-model Generated_Input | ~2 min |
| Official Output generation (generate-all and bundles 01 to 07) | ~30 to 50 min |
| Full offline test suite | 25 to 40 min |

## Reproducing the paper

| What | Where |
| :-- | :-- |
| Figures 1 and 2 as printed, with source data and drawing script | `post_review/camera_ready/figure1/`, `figure2/`, `scripts/` |
| Bodies of Tables 1 and 2 and of the supplement's tables | `post_review/camera_ready/table_bodies/` |
| The pipeline schematic at the top of this page (a figure of the Technical Supplement) | `post_review/camera_ready/schematic/`, drawn by `scripts/make_schematic.py` |
| One predictor on the suites of seven selectors; separated deployment samples; candidate-bank and mixture controls; cutoff audit | `post_review/selector_analyses/` |
| Leave-one-family-out, library size, distance to the library, score aliasing; an independent second implementation of the selector analyses | `post_review/family_library_analyses/` |
| Language-model values under the stated invalid-action rule | `post_review/llm_invalid_rule/` |
| Language-model repeats of 28 October 2026, every call with its raw reply | `post_review/llm_october_repeats/` |
| Menu banks, agent populations, experiment grid and the deliverables of the submitted paper (Output bundles 01 to 07) | [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), sections 3 to 10 |
| Every statement added after review, with its result file and script | [`post_review/STATEMENT_MAP.md`](post_review/STATEMENT_MAP.md) |

The pipeline (`benchmark_pipeline/`, `agent_runner/`) is the one submitted for
review and is unchanged. Everything added after review is in `post_review/`;
[`post_review/README.md`](post_review/README.md) gives the commands for each
analysis. Four points matter when comparing numbers; each opens for the
details.

<details>
<summary><b>Language-model values.</b> The pipeline regenerates the values of the submitted paper; the camera-ready values come from <code>post_review/llm_invalid_rule/</code>.</summary>

<br>

The pipeline (Output bundle 04, `EXPECTED_RESULTS.json`,
`REPRODUCIBILITY.md`) regenerates the language-model numbers of the
*submitted* paper, which scored the harness's repaired actions (abstained
error 0.338). The camera-ready paper applies the stated invalid-action rule
(0.400). The corrected values are produced by `post_review/llm_invalid_rule/`,
not by the pipeline.

</details>

<details>
<summary><b>Exact ties in scheduling.</b> Three tie-sensitive ratios of the paper are reproduced through a preserved tie witness, not by the current default.</summary>

<br>

The current default does not reproduce the paper's three tie-sensitive
scheduling ratios (it yields 2.09 / 113.5 / 53.7 to 237.5). The preserved,
fingerprint-bound historical tie witness reproduces them (2.02 / 112.3 /
53.2 to 233.8) through the same downstream computation, with every differing
action proven exactly co-optimal; Output bundle 07 recomputes and reports
this. All other paper claims regenerate from the current default.

The witness ships outside the artifact store:
`benchmark_pipeline/docs/provenance/historical_tie_witness.json.gz` is the tie
realization of the study's original Core build, and
`historical_tie_witness.binding.json` binds it to the scientific inputs, so
that the witness is rejected if the Seed, configuration, objectives, split or
tie structure ever change scientifically
(`benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`).

</details>

<details>
<summary><b>Platforms.</b> The expected checksums were recorded on Apple silicon; on x86-64 two of them differ. Windows needs WSL.</summary>

<br>

The expected checksums in `EXPECTED_RESULTS.json` and the "current default"
values above were recorded on Apple silicon (macOS). A few exact ties between
equally good scheduling actions are decided by the machine's floating-point
library, so on x86-64 the regenerated core-matrix payload checksum
(`c60e3522...`) and tie-structure checksum (`f72e9741...`) differ from the
expected ones, `REPRODUCIBILITY.md` section 6 ends with exit code 3, and
bundle 07 declines to apply the historical witness, exactly as that section
describes for changed inputs. Tie counts, the deployed-algorithm and
language-model payloads, regret, and everything computed from regret are the
same on both. On x86-64 the regenerated default gives 2.02 for the scheduling
wrong-regime ratio, the paper's value. `post_review/README.md` ("Platform
differences in exact ties") gives the measured effect on the selector
comparison.

Windows is not supported natively (the pipeline uses the POSIX-only modules
`fcntl` and `resource`); use macOS, Linux or WSL. The Git repository also
tracks the demonstration fixtures that `PROJECT_STRUCTURE.md` lists as
excluded from the archive; the reproduction path does not use them. Eighty of
those fixture files have paths longer than 200 characters (up to 416), so in a
native Windows checkout clone with `git -c core.longpaths=true clone <url>`;
without it the checkout stops partway. The archive itself has no path longer
than 116 characters.

</details>

<details>
<summary><b>Determinism and model calls.</b> Scientific content regenerates exactly from the shipped inputs, and no reproduction step calls a model or an API.</summary>

<br>

* Seed and Generated_Input **scientific content** regenerates exactly from the
  shipped inputs; Output **scientific values** are deterministic under the
  pinned environment.
* The core/deployed/llm-derived artifacts are `payload-identical` across
  independent rebuilds (every member except the manifest byte-identical;
  compare by the recorded payload checksum). Seed and tie-structure zips are
  `content-stable` (timestamps and upstream checksums may differ; compare by
  the scientific-input fingerprint). Output bundles embed fresh study ids,
  runtimes and re-rendered figures on every build.
* No step of the reproduction path calls a model or an API; network is needed
  only for the one-time dependency installation. One shipped script can call a
  provider: `post_review/family_library_analyses/scripts/llm_repeat_runner.py`,
  which collected the repeats of 28 October 2026. It is kept as the record of
  how they were collected. No reproduction step runs it, and running it in
  live mode would make paid calls whose replies need not equal the saved ones.
* Every generated artifact derives from root seed 2099 (run id
  `seed_2099_cfg_8f11d6007bac`).

</details>

## Repository layout

```
benchmark_pipeline/       menu generation, experiment grid, dashboard,
                          paper-deliverable (Output) generation, tests
agent_runner/             agent evaluation: reference and held-out library
                          construction, deployed algorithms, offline
                          derivation of the language-model matrices
reference_artifacts/      the run-scoped artifact store; ships only the
                          preserved Collected_Input (see below)
post_review/              camera-ready additions: analyses added after
                          review, the corrected language-model scoring, the
                          October 2026 repeat calls, paper tables and figures
EXPECTED_RESULTS.json     machine-readable expected values, fingerprints,
                          tie counts, claim statuses, verify commands
requirements.txt          direct dependencies
requirements-lock.txt     exact tested dependency pins
setup_env.sh              one-command environment setup
SHA256SUMS                sha256 of every shipped member except itself
                          (in the archive only)
```

The guides (`REPRODUCIBILITY.md`, `DOCUMENTATION.md`, `PROJECT_STRUCTURE.md`)
are listed under [Documentation](#documentation).

**This is a lean source package.** It ships source, configuration, tests,
environment pins, documentation and the preserved evidence that cannot be
regenerated, and deliberately no pre-generated `Seed/`, `Generated_Input/` or
`Output/` artifacts. All scientific state lives in `reference_artifacts/`, a
run-scoped store with four categories (full contract in `DOCUMENTATION.md`):

| Category | Meaning | In this package |
| :-- | :-- | :-- |
| `Seed/` | The frozen menu banks (deterministic from a seed) | not shipped; you generate it (`REPRODUCIBILITY.md` §3) |
| `Collected_Input/` | Externally observed evidence that cannot be regenerated (the language-model collection and its original response cache) | **preserved evidence, shipped** |
| `Generated_Input/` | Deterministic derivations from Seed and Collected_Input (agent matrices, tie-possibility record) | not shipped; you generate it (§5) |
| `Output/` | The paper deliverables (bundles 01 to 07) | not shipped; you generate it (§7) |

## Documentation

| Document | Contents |
| :-- | :-- |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | The executable reproduction contract: exact commands, expected values, troubleshooting and recovery |
| [`DOCUMENTATION.md`](DOCUMENTATION.md) | Architecture, data flow, artifact-store contract, what is preserved versus regenerated, known limitations |
| [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) | The complete shipped tree with the purpose and category of each item, the directories that appear during regeneration, and what is intentionally excluded |
| [`post_review/README.md`](post_review/README.md) | The analyses added for the camera-ready version and how to rerun them |
| [`post_review/STATEMENT_MAP.md`](post_review/STATEMENT_MAP.md) | Every added statement, the file that holds its number and the script that wrote it |
| [`benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`](benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md) | Exact action-score ties, the preserved historical tie realization, its scientific-input binding, and the tie-validation deliverable (bundle 07) |

## Citation

```bibtex
@inproceedings{sinchaisri2027rulereveal,
  title     = {RuleReveal: Deployment-Aware Diagnostic Benchmarks for Decision Agents},
  author    = {Sinchaisri, Wichinpong Park and Chen, Nicholas and Guan, Jiaming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and contact

The code is released under the MIT license ([`LICENSE`](LICENSE)). For
questions, open an issue in
<https://github.com/bobalabx/rule-reveal-AAAI-2027> or write to the
corresponding author named in the paper.
