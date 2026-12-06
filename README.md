# RuleReveal — Code and Data Package

Code and data supplement for *RuleReveal: Deployment-Aware Diagnostic
Benchmarks for Decision Agents* (AAAI-27, camera-ready version), by
Wichinpong Park Sinchaisri, Nicholas Chen, and Jiaming Guan.

RuleReveal selects a small, fixed benchmark of decision menus that preserves
deployment-relevant behavioral distinctions among decision agents. This
package contains the complete pipeline that generates the paper's menu
banks, agent populations, experiment grid, and paper deliverables, together
with the preserved language-model observation evidence the study collected.

**This is a lean source package.** It ships source, configuration, tests,
environment pins, documentation, and the non-regenerable preserved evidence
— and deliberately **no** pre-generated `Seed/`, `Generated_Input/`, or
`Output/` artifacts. You regenerate all three from the shipped inputs by
following `REPRODUCIBILITY.md` (command line) or the dashboard's
**Reproduce** tab (same steps, clickable); both drive the same producers.

## Camera-ready additions

The pipeline in this package is the one submitted for review and is
unchanged. Everything added after review is in `post_review/`; start with
`post_review/README.md`. It contains the analyses reported in the
camera-ready paper and its Technical Supplement (one predictor on the suites
of seven selectors, leave-one-family-out, library size, candidate-bank and
mixture controls, the cutoff audit, score aliasing), the rescoring of the
language-model collection under the stated invalid-action rule, the
language-model repeats collected on 28 October 2026, and
`post_review/STATEMENT_MAP.md`, which maps every added statement to its
result file and script.

**Language-model values.** This pipeline (Output bundle 04,
`EXPECTED_RESULTS.json`, `REPRODUCIBILITY.md`) regenerates the
language-model numbers of the *submitted* paper, which scored the harness's
repaired actions (abstained error 0.338). The camera-ready paper applies the
stated invalid-action rule (0.400). The corrected values are produced by
`post_review/llm_invalid_rule/`, not by this pipeline.

## Repository layout

```
README.md                 this file
DOCUMENTATION.md          architecture, artifact contract, provenance model
REPRODUCIBILITY.md        the authoritative copy-pasteable reproduction path
PROJECT_STRUCTURE.md      every shipped file group, its category/purpose,
                          what appears during regeneration, and what was
                          deliberately excluded
EXPECTED_RESULTS.json     machine-readable expected values, fingerprints,
                          tie counts, claim statuses, verify commands
LICENSE                   MIT license
requirements.txt          direct dependencies
requirements-lock.txt     exact tested dependency pins
setup_env.sh              one-command environment setup (checks the Python
                          version first; tested with CPython 3.14.0)
SHA256SUMS                sha256 of every shipped member except itself
benchmark_pipeline/       menu generation, experiment grid, dashboard,
                          paper-deliverable (Output) generation, tests
agent_runner/             agent evaluation: reference/held-out library
                          construction, deployed algorithms, offline
                          derivation of the language-model matrices
reference_artifacts/      the run-scoped artifact store; ships ONLY the
                          preserved Collected_Input (see below)
post_review/              camera-ready additions: analyses added after
                          review, the corrected language-model scoring,
                          the October 2026 repeat calls, paper table
                          bodies (see post_review/README.md)
```

## The four artifact categories

All scientific state lives in `reference_artifacts/`, a run-scoped store
with four categories (full contract in `DOCUMENTATION.md`):

| Category | Meaning | In this package |
| -------- | ------- | --------------- |
| `Seed/` | The frozen menu banks (deterministic from a seed) | **not shipped — you generate it** (REPRODUCIBILITY §3) |
| `Collected_Input/` | Externally observed evidence that cannot be regenerated (the language-model collection and its original response cache) | **preserved evidence — shipped** |
| `Generated_Input/` | Deterministic derivations from Seed + Collected_Input (agent matrices, tie-possibility record) | **not shipped — you generate it** (§5) |
| `Output/` | The paper deliverables (bundles 01–07) | **not shipped — you generate it** (§7) |

Two preserved items ship outside the store:
`benchmark_pipeline/docs/provenance/historical_tie_witness.json.gz` — the
tie realization of the study's original Core build — and its
scientific-input binding `historical_tie_witness.binding.json`, which
fail-closed rejects the witness if the Seed, configuration, objectives,
split, or tie structure ever change scientifically
(`benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`).

## Quick start

```bash
bash setup_env.sh                       # checks Python (3.12–3.14), installs pins
source .venv/bin/activate
shasum -a 256 -c SHA256SUMS             # verify the shipped members
```

then follow `REPRODUCIBILITY.md` §3–§10 (the single authoritative command
sequence), or start the dashboard and use its **Reproduce** tab:

```bash
cd benchmark_pipeline
python scripts/serve_dashboard.py --port 8000 --no-previews
# open http://127.0.0.1:8000 → Reproduce
```

If you cloned the Git repository instead of unpacking the archive, skip the
`shasum` line: `SHA256SUMS` is written when the archive is built and is not
tracked. The repository also tracks the demonstration fixtures that
`PROJECT_STRUCTURE.md` lists as excluded from the archive; the reproduction
path does not use them. Eighty of those fixture files have paths longer than
200 characters (up to 416), so on Windows clone with
`git -c core.longpaths=true clone <url>`; without it the checkout stops partway.
The archive itself has no path longer than 116 characters.

## Reproducibility, stated precisely

* Seed and Generated_Input **scientific content** regenerates exactly from
  the shipped inputs; Output **scientific values** are deterministic under
  the pinned environment.
* The core/deployed/llm-derived artifacts are `payload-identical` across
  independent rebuilds (every member except the manifest byte-identical —
  compare by the recorded payload checksum); Seed/tie-structure zips are
  `content-stable` (timestamps/upstream checksums may differ — compare by
  the scientific-input fingerprint); Output bundles embed fresh study ids,
  runtimes, and re-rendered figures on every build.
* The **current default does not reproduce the paper's three tie-sensitive
  scheduling ratios** (it yields 2.09 / 113.5 / 53.7–237.5). The preserved,
  fingerprint-bound historical tie witness reproduces them (2.02 / 112.3 /
  53.2–233.8) through the same downstream computation, with every differing
  action proven exactly co-optimal — recomputed and reported by Output
  bundle 07. All other paper claims regenerate from the current default.
* No step of the reproduction path calls a model or an API; network is
  needed only for the one-time dependency installation. One shipped script
  can call a provider: `post_review/family_library_analyses/scripts/
  llm_repeat_runner.py`, which collected the repeats of 28 October 2026. It
  is kept as the record of how they were collected. No reproduction step
  runs it, and running it in live mode would make paid calls whose replies
  need not equal the saved ones.
* **Platforms (added for the camera-ready release).** The expected checksums
  in `EXPECTED_RESULTS.json` and the "current default" values above were
  recorded on Apple silicon (macOS). A few exact ties between equally good
  scheduling actions are decided by the machine's floating-point library, so
  on x86-64 the regenerated core-matrix payload checksum (`c60e3522...`) and
  tie-structure checksum (`f72e9741...`) differ from the expected ones,
  `REPRODUCIBILITY.md` section 6 ends with exit code 3, and bundle 07
  declines to apply the historical witness, exactly as that section
  describes for changed inputs. Tie counts, the deployed-algorithm and
  language-model payloads, regret, and everything computed from regret are
  the same on both. On x86-64 the regenerated default gives 2.02 for the
  scheduling wrong-regime ratio, the paper's value.
  `post_review/README.md` ("Platform differences in exact ties") gives the
  measured effect on the selector comparison. Windows is not supported
  natively (the pipeline uses the POSIX-only modules `fcntl` and
  `resource`); use macOS, Linux or WSL.
* Every generated artifact derives from root seed 2099 (run id
  `seed_2099_cfg_8f11d6007bac`).

## Expected runtime and hardware

Measured on an 8-core laptop (Apple silicon, 16 GB RAM); no GPU; ~1 GB
disk for the environment plus ~150 MB regenerated artifacts:

| Step | Approx. time |
| ---- | ------------ |
| Environment setup (network required once) | 3–5 min |
| Seed generation + freeze + persist | ~6 min |
| Core Generated_Input incl. learned-agent training + tie structure | ~20 min |
| Deployed + LLM Generated_Input | ~2 min |
| Official Output generation (generate-all + bundles 01–07) | ~30–50 min |
| Full offline test suite | 25–40 min |

## Documentation pointers

* `DOCUMENTATION.md` — architecture, data flow, artifact-store contract,
  what is preserved versus regenerated, known limitations.
* `REPRODUCIBILITY.md` — the executable reproduction contract, with exact
  commands, expected values, and troubleshooting/recovery.
* `PROJECT_STRUCTURE.md` — the complete shipped tree with per-item purpose
  and category, the directories that appear during regeneration, and what
  is intentionally excluded.
* `benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md` — exact action-score
  ties, the preserved historical tie realization, its scientific-input
  binding, and the tie-validation deliverable (bundle 07).

## License, citation and contact

The code is released under the MIT license (`LICENSE`). To cite the paper:

```bibtex
@inproceedings{sinchaisri2027rulereveal,
  title     = {RuleReveal: Deployment-Aware Diagnostic Benchmarks for Decision Agents},
  author    = {Sinchaisri, Wichinpong Park and Chen, Nicholas and Guan, Jiaming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The repository is <https://github.com/bobalabx/rule-reveal-AAAI-2027>. For
questions, open an issue there or write to the corresponding author named in
the paper.
