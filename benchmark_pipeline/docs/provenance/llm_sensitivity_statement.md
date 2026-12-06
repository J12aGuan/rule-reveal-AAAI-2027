# LLM deployment-menu sample: documentation and sensitivity

Task 5. The language-model case study evaluates 250 paired deployment templates
per regime rather than the full 1,000-menu bank. This documents how those 250
were chosen and measures how much target noise the smaller bank can introduce,
using deterministic reference agents only, so no API calls were needed.

---

## 1. How the 250 templates were selected

Verbatim from `llm_grid_2099.py`:

    SEED = 20990722
    rnd = random.Random(SEED)
    bases = rnd.sample(sorted(m.base_menu_id.tolist()), 250)

A single uniform draw without replacement of 250 **latent template ids** from
the sorted list of all 1,000 base template ids in the matched deployment bank.
The matched and shifted menu ids are then looked up from those same bases.

**Independently reproduced.** Re-running
`random.Random(20990722).sample(sorted(base_menu_id), 250)` against the frozen
bank returns the recorded list exactly, element for element and in order.

## 2. Was selection made before any language-model response was seen?

**Yes.** The draw depends only on the frozen menu bank: it reads
`base_menu_id` from `menus.csv` and consumes a fixed seed. No model output, no
screen result, and no agent identity enters it. The sample is written to
`deployment_sample.json` during setup, before the screen and before collection,
and the file records the seed and run id alongside the ids.

## 3. Seed and deterministic rule

Seed `20990722`, Python `random.Random`, `sample(sorted(bases), 250)`. Sorting
before sampling is what makes the draw reproducible: it removes any dependence
on the row order in which the bank happens to be read.

## 4. Is the same set used for every language-model agent?

**Yes.** The stored matrices are agent-by-menu with a single shared column set,
so every agent is evaluated on the identical 250 menus in each regime. The sets
recorded in `deployment_sample.json` are identical to the columns actually
present in the matrices, in both regimes, and there are no missing cells.

## 5. Do matched and shifted use the same latent templates?

**Yes.** Both are derived from the same 250 base ids, and the trailing template
numbers of the matched and shifted id sets are identical. The pairing that the
design depends on, where the two versions of a menu differ only in item risk,
is therefore preserved in the subsample.

**Summary.** The 250 are a fixed random subset of latent templates, drawn from
the frozen bank under seed 20990722 before any language-model evaluation,
shared by every agent, and paired across regimes.

---

## 6. Sensitivity: full 1,000 against the 250 used for language models

Mean deployment regret per reference agent, 122 agents per domain, computed on
the full bank and on the exact 250 templates used for the language-model study.

| regime | Pearson r | Spearman rho | mean abs diff | max abs diff |
|---|---:|---:|---:|---:|
| matched | 0.999737 | 0.995368 | 0.002491 | 0.020479 |
| shifted | 0.999201 | 0.998461 | 0.003159 | 0.019935 |

**Reading.** Subsampling to a quarter of the bank perturbs an agent's mean
deployment regret by 0.0025 on average under matched and 0.0032 under shifted,
which is 1.3% and 2.9% of the between-agent standard deviation of the same
quantity. The worst single perturbation across all 244 agent-regime pairs is
0.020.

**Against the quantity it feeds.** Language-model deployment regret spans 0.212
to 0.924 with a standard deviation of 0.195 across the 19 analyzed agents. The
worst-case subsampling shift of 0.020 is about a tenth of that spread, and the
typical shift is roughly a hundredth. The 250-template bank is therefore not a
material source of target noise for any language-model comparison in the paper,
and rank order is essentially untouched, with Spearman correlation above 0.995
in both regimes.

**Caveat worth stating.** This measures sampling noise in the *target* only. It
is computed on deterministic reference agents, so it isolates the effect of the
smaller menu bank from the response variability of the language-model agents
themselves, which is measured separately in the repeat pass. The two sources do
not combine here.

---

## Artifacts

    llm_runs_2099/deployment_sample.json          the 250 bases, matched and shifted ids, seed, run id
    LLM_DEPLOYMENT_SUBSAMPLE_SENSITIVITY.json     the table above, machine readable
    rulereveal_kit/llm_grid_2099.py               the selection code, lines around deployment_bases()
