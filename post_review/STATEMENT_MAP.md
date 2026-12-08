# Where each added statement comes from

Paths are relative to `post_review/`. "Main" is the camera-ready paper and
"Supp." is the Technical Supplement, section *Additional Analyses* unless
another section is named. `SA` abbreviates
`selector_analyses/results/rebuttal_20261027` and `FL` abbreviates
`family_library_analyses`.

## Selector comparison

| Statement | Result file | Written by |
|---|---|---|
| Main Table 1; Supp. tables of error by selector at budgets 4, 8, 16, both readouts, three strata; library-mean rows | `SA/cross_selector_summary.csv` | `selector_analyses/analysis/run_work_packet.py`; table bodies by `camera_ready/scripts/make_tables.py` and `merge_cross.py` |
| RuleReveal lower than 94 to 100 of 100 random suites | `SA/random_draw_position.csv` | same run |
| Paired bootstrap intervals (20,000 resamples of test agents), lower / equal / higher counts | `FL/J1/bootstrap_ci.csv`, which counts two errors as equal when they differ by less than 1e-12 (the printed counts). `SA/agent_contrasts.csv` counts exact floating-point equality instead and therefore gives 36 / 6 / 13 where the paper prints 36 / 8 / 11 | `FL/scripts/j1_bootstrap_ci.py`; `selector_analyses/analysis/agent_contrasts.py` |
| Residual ambiguity and diagnostic radius of every selector's suite; ratios against unweighted disagreement at budgets 4, 8 and 16 (1.00 to 2.72 in eleven of twelve cases, 0.69 in matched scheduling at budget 16); random-selection ratios of this layer's 100 draws (57.7 and 104.3) | `SA/suite_diagnostics.csv` | `selector_analyses/analysis/run_work_packet.py` |
| A(empty), A(full bank), share of ambiguity removed, uniform priors, 7,381 pairs | `SA/j5_scale_diagnostics.csv`, `SA/reference_priors.csv`; `FL/J5/diagnostic_scale.csv` | `selector_analyses/analysis/j5_scale_diagnostics.py`; `FL/scripts/j4_j5.py` |
| Separated deployment samples, 100 template splits | `FL/J2/multisplit_cells.csv`, `FL/J2/multisplit_summary.csv`; canonical split in `SA/split_evaluation.csv` | `FL/scripts/j2_multisplit.py`; `selector_analyses/analysis/split_evaluation.py` |
| External optimization algorithms by selector | `SA/external_population_summary.csv` | `selector_analyses/analysis/external_evaluation.py`; table body by `camera_ready/scripts/make_tables3.py` |
| Tie handling (0.0012 to 0.0088; five of 96 orderings; two builds of the scheduling matrices: 33 of 36 suites identical, errors within 1.2e-5) | `SA/heldout_tie_sensitivity/heldout_tie_summary.csv`, `SA/consistent_tie_sensitivity/`, `SA/tie_lane_sensitivity/`. The regret-vector readout cannot change, because tied actions have equal regret (`../benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`) | `selector_analyses/analysis/heldout_tie_sensitivity.py`, `consistent_tie_sensitivity.py` |

## Library coverage

| Statement | Result file | Written by |
|---|---|---|
| Leave-one-family-out: removed, intact, size-matched, library mean, recalibrated abstention; unweighted selector and regret-vector readout; finer family folds | `FL/N1/family_exclusion.csv`, `FL/N1/family_exclusion_aggregate.csv`; family definitions in `FL/N0/family_registry.csv`, `FL/N0/fold_eligibility.csv` (the registry also shows that the one learned scheduling test agent is an outside-family agent of the original split, so the 55 represented-family agents are 9 + 46); removal masks in `FL/N1/library_masks.csv` | `FL/scripts/n1_family_exclusion.py`, `n1_aggregate.py`, `n0_registry_evidence.py`; body of main Table 2 (matched deployment, threshold and linear families) by `camera_ready/scripts/make_tables.py` |
| Fixed-suite variant | `FL/N1/family_exclusion_fixed_suite.csv` | `FL/scripts/n1_fixed_suite.py` |
| Library size (20 random subsets per size) | `FL/N2/library_size.csv`, `FL/N2/library_size_long.csv`, `FL/N2/library_size_masks.csv` | `FL/scripts/n2_size_proximity.py`, `n2_post.py` |
| Median and 90th-percentile regret distance to the nearest reference agent | `FL/N2/proximity_summary.csv`, `FL/N2/nearest_deployment_distance.csv` | `FL/scripts/n2_size_proximity.py` and `n2_post.py` (distances), `n2_proximity_j2folds.py` (summary) |
| Proximity bound holds for all 156 exact-signature cases | `FL/N2/prop6_bound_summary.csv`, `FL/N2/prop6_bound_check.csv` | `FL/scripts/prop6_bound_check.py` |

## Deployment weighting, candidate bank, cutoff

| Statement | Result file | Written by |
|---|---|---|
| Wrong-regime penalty in both directions and under both distances; mixture weights (28 of 30 cells) | `SA/mixture_grid.csv`, `SA/mixture_regret/mixture_grid.csv`; second implementation in `FL/J3/wrong_regime_ratios.csv`, `FL/J3/mixture_grid.csv` | `selector_analyses/analysis/mixture_controls.py`; `FL/scripts/j3_bank_mixture.py`; values printed by `camera_ready/scripts/make_tables2.py` |
| RuleReveal restricted to one half of the candidate bank | `SA/bank_controls.csv`, `SA/bank_suites.csv` | `selector_analyses/analysis/bank_controls.py` |
| Cutoff rule is not binding; same cutoffs for targets 0.025, 0.05, 0.10 and minimum counts 10 and 20 | `SA/cutoff_rule_audit.csv`, `SA/threshold_sensitivity.csv`, `SA/risk_coverage.csv` | `selector_analyses/analysis/cutoff_audit.py` |
| Frequency of score-tied pairs with different deployment regret | `FL/N4/score_aliasing.csv`, `FL/N4/score_aliasing_examples.csv` | `FL/scripts/n3_n4.py` |

## Losses and reversals stated in the final text

These statements were added after a last comparison of the text with the result
files. Each is read directly from a file listed above; the column and row are
given so that the value can be found without running anything.

| Statement | Result file and where to look |
|---|---|
| Main: two of the eight removed-family errors exceed the library mean's (0.190 against 0.061); unweighted disagreement predicts the removed family better in three of the four matched-deployment cells. Supp.: 0.155 against 0.190, 0.015 against 0.022, 0.067 against 0.068; higher in four and equal in one of the other five; with the regret-vector readout lower in six of eight (0.108 against 0.198); regret-vector readout on RuleReveal's suite lower in five of eight (0.190 to 0.066); range 0.010 to 0.198 | `FL/N1/family_exclusion.csv`, rows with `fold_type` broad and `condition` excluded, column `mae_family` by `selector` and `readout`, and `mae_family_null` for the library mean |
| Supp.: with the suite held fixed the increase is at least nine tenths of the increase after reselection in seven of eight cells; exception 0.008 against 0.022 | `FL/N1/family_exclusion_fixed_suite.csv`, columns `mae_family_intact`, `mae_family_fixed_suite`, `mae_family_reselected` (RuleReveal, action readout) |
| Supp.: the unweighted-minus-RuleReveal interval excludes zero in seven of 24 budget, readout and cell combinations, one of them under matched deployment (budget 4, regret-vector readout, scheduling); none at budget 16; 18 of 56 and 35 of 55 agents with equal errors | `FL/J1/bootstrap_ci.csv`, rows with `selector` unweighted_disagreement, columns `diff_ci_lo`, `diff_ci_hi`, `agents_tied` |
| Supp.: across all test agents, regret-vector readout, RuleReveal below unweighted disagreement in three of four cells (above in matched scheduling, 0.0134 against 0.0098); action readout at budgets 4 and 16; outside-family error above the library mean at budget 16 (0.162 against 0.141); regret-vector against action readout on RuleReveal's menus (0.0085 against 0.0165, 0.0106 against 0.0261; outside-family 0.097 to 0.126 against 0.159 to 0.256) | `SA/cross_selector_summary.csv`, column `mae` by `population`, `readout`, `budget` |
| Supp.: design-objective table, random-selection row (means of `A` and `diagnostic_radius` over the 100 draws) | `SA/cross_selector_summary.csv`, `method` random; per-draw values in `SA/suite_diagnostics.csv`; row written by `camera_ready/scripts/make_tables.py` |
| Supp.: on separated samples RuleReveal is lower than unweighted disagreement in 100, 100, 100 and 32 of 100 splits; means 0.0041 against 0.0040 in matched subset selection | `FL/J2/multisplit_summary.csv`, columns `splits_rulereveal_lower`, `mae_rep_mean` (action readout) |
| Supp.: unweighted disagreement has the lower median error in four of twelve smaller-library cells | `FL/N2/library_size.csv`, column `mae_rep_median` by `selector`, `L`, `regime` (action readout) |
| Supp.: unweighted disagreement leaves less residual ambiguity than the mixture-weighted suite in four of 30 cells and has lower represented-family error in seven; matched weights under shifted deployment give 0.0044 in subset selection (0.0027 with shifted weights, 0.0045 unweighted); identical scheduling suites | `SA/mixture_grid.csv`, columns `A` and `mae` by `strategy`, `mixture_lambda`, `budget` (action distance, action readout, represented-family agents; shifted deployment is `mixture_lambda` 0) |
| Supp.: on the two half banks unweighted disagreement leaves less residual ambiguity in four of eight cells (0.66 times at the least) and has higher represented-family error in all eight; matched scheduling error 0.00117 against 0.00123 on shifted-origin menus | `SA/bank_controls.csv`, columns `A` and `mae` by `method` and `bank_restriction` |
| Supp.: no pair with nearly equal regret vectors (157, 385, 164, 385 pairs) differs in deployment regret by more than 0.05 | `FL/N4/score_aliasing.csv`, rows with `nearness` regret_vector_distance, `c` 0.01, `selector` rulereveal_direct |
| Supp.: external algorithms, RuleReveal below unweighted disagreement in both subset cells (0.072 against 0.079 and 0.088) and for scheduling at budget 16 under shifted deployment (0.197 against 0.215); above the library mean for matched scheduling at budgets 4 and 16 (0.177 and 0.190 against 0.170); regret-vector readout 0.05 to 0.14 against 0.07 to 0.22 | `SA/external_population_summary.csv`, column `mae` by `method`, `readout`, `budget` |
| Supp.: re-resolving held-out ties raises RuleReveal's scheduling error to 0.0088 and 0.0134, the highest of the seven selectors (unweighted disagreement 0.0046 and 0.0065) | `SA/heldout_tie_sensitivity/heldout_tie_summary.csv`, column `lex_last` |
| Supp.: a consistent alternative tie rule changes 41 of 192 orderings in the all-agent and outside-family strata; 0.0178 against 0.0186 and 0.0130 against 0.0147 | `SA/consistent_tie_sensitivity/consistent_tie_ordering_flips.csv` (one row per changed ordering), `consistent_tie_summary.csv` |
| Supp.: over all 19 language-model configurations, 0.3397 on the unweighted suite against 0.3401 on the case-study suite under the stated rule (0.290 against 0.287 under the repaired coding) | `llm_invalid_rule/results/n3_invalid/agents.csv`, mean of `abs_err` for `population` final_19_july by `suite` and `lane` (invalid, historical) |
| Supp.: among abstained agents the nearest-signature prediction is worse than the library mean (0.111 against 0.096 for nine subset algorithms, 0.203 against 0.182 for 13 scheduling algorithms, 0.400 against 0.381 for 16 language-model configurations; outside-family test agents 0.275 against 0.244 and 0.221 against 0.214); among accepted external agents 0.048 against 0.121, 0.007 against 0.014, 0.019 against 0.290 | `SA/external_population_original_predictions.csv` and `SA/original_predictions.csv`: columns `absolute_error`, `signature_free_baseline_error`, `novelty_score` (abstained when above 0.375 in subset selection, 0.25 in scheduling; action readout; outside-family test agents are `represented_family` False). Language models: `llm_invalid_rule/results/n3_invalid/agents.csv`, `abs_err` against the absolute difference between `true_regret` and the library-mean prediction 0.0745 (`signature_free_baseline_prediction` in `SA/original_predictions.csv`), lane invalid, case-study suite |
| Supp.: overall count, another selector lower than RuleReveal in 228 of 576 comparisons (13, 52, 82 and 81 of 144 by population); unweighted disagreement lower in 43 of 96 (5, 10, 15, 13 of 24) and equal in 8 | `SA/cross_selector_summary.csv` and `SA/external_population_summary.csv`: column `mae` of each of the six other selectors against `method` rulereveal, over `budget` 4, 8, 16, both `readout` values, the four cells and the four `population` values (the `library_mean` rows are not selectors and are left out) |
| Supp.: the six outside-family scheduling test agents are five dispatch heuristics and one learned policy with error below 0.0001; 0.221 over the five against 0.184 over the six; novelty AUROC 1.00 for the five against the other 56, 0.90 for the six against 55 | `SA/original_predictions.csv`, scheduling test rows with `represented_family` False, column `absolute_error` |

## Language-model agents

| Statement | Result file | Written by |
|---|---|---|
| Invalid-action coding: 2,430 of 19,000 decisions (1,728 fallback, 702 capacity repairs) | `llm_invalid_rule/results/n3_invalid/invalid_counts.csv` | `llm_invalid_rule/scripts/n3_invalid_correction.py` |
| Per-configuration table (invalid share, novelty, regret, error under both codings) | `llm_invalid_rule/results/n3_invalid/agents.csv` | same; table body by `camera_ready/scripts/make_tables2.py` |
| Accepted 3 of 19 at 0.019, abstained 0.400, mean regret 0.441, and the same quantities on the shifted and unweighted suites | `llm_invalid_rule/results/n3_invalid/population.csv` | `n3_invalid_correction.py` |
| Corrected statements in the supplement's external-agent section (screen passes 31, persona ranges, companion stability 0.85, consensus 88 percent, additional Anthropic configurations) | `llm_invalid_rule/CORRECTED_TABLE.md`, `llm_invalid_rule/results/n3_invalid_final/corrected_table.csv`, `results/n3_invalid_stability/` | `n3_supplement_llm_checks.py`, `n3_invalid_stability.py`, `n3_invalid_screening.py`, `n3_invalid_final_table.py` |
| October repeats (79 percent of 152 cells identical, novelty varies for 6 of 19, three accepted in every repeat; shifted and unweighted suites) | `llm_invalid_rule/results/n3_invalid_stability/stability_summary.csv`, `llm_invalid_rule/results/n3_invalid/fresh_repeat_acceptance.csv`; call records in `llm_october_repeats/provenance_calls_fresh.csv` | `n3_invalid_stability.py`; calls by `FL/scripts/llm_repeat_runner.py` |
| July answer equals October modal answer in 86 percent of cells; 6 of 19 signatures | `llm_invalid_rule/results/n3_invalid_stability/original_vs_fresh_modal.csv` | `n3_invalid_stability.py` |
| Eleven completed configurations (none accepted, abstained error 0.675, mean regret 0.767) and five 4,000-token configurations (three accepted on the modal signature, two in every repeat), kept apart | `llm_invalid_rule/results/n3_invalid/population.csv`, `llm_invalid_rule/results/n3_invalid_stability/stability_summary.csv`; `llm_october_repeats/relaxed_lane_summary.csv` | `n3_invalid_correction.py`, `n3_invalid_stability.py` |
| Three additional Anthropic configurations (mean regret 0.97, error 0.91 against 0.90 for the library mean) and the personas of the seven additional signatures | `llm_invalid_rule/results/n3_invalid/supplement_llm_checks.csv` | `n3_supplement_llm_checks.py` |
| October repeats: 16,496 recorded decisions and 17.8 million tokens over all calls | `llm_october_repeats/token_tally.csv`, `provenance_calls_fresh.csv` | `FL/scripts/token_tally.py` |
| Timing of the October calls (the seven repeats of a cell span a median of two seconds; 29-minute run) | `llm_october_repeats/protocol_deviations.md`, timestamps in `provenance_calls_fresh.csv` | `FL/scripts/n3_protocol_notes.py` |
| Figure 2 with corrected language-model values | `camera_ready/figure2/fig_outoflibrary_source_data.json`, `fig_outoflibrary_changes.json` | `camera_ready/scripts/render_fig2_camera_ready.py` (source data); `camera_ready/scripts/draw_figures.py` (the drawing printed in the paper) |
| Figure 1 (values unchanged from the submitted paper) | `camera_ready/figure1/fig_efficiency_source_data.json` | `camera_ready/scripts/make_fig1_source_data.py` (source data); `camera_ready/scripts/draw_figures.py` (the drawing printed in the paper) |

## Numbers that come from the submitted pipeline

The following main-text numbers were in the submitted paper and are produced by
the parent pipeline, not by this layer. They are recomputed when the pipeline
is regenerated (`../REPRODUCIBILITY.md`), and `../EXPECTED_RESULTS.json`
records the tie-sensitive ones.

| Statement | Where it is recomputed |
|---|---|
| Random selection leaves 61.7 and 112.3 times RuleReveal's residual (100 draws of the submitted pipeline; this layer's own 100 draws give 57.7 and 104.3) | Output bundle 02; `tie_sensitive_values` in `../EXPECTED_RESULTS.json` for 112.3 |
| Maximum average regret and the geometric baselines leave 11.6 to 79.1 and 53.2 to 233.8 times as much; wrong-regime penalty 1.56 and 2.02 | Output bundles 02 and 07; reproduced independently in `SA/suite_diagnostics.csv` |
| Fifth percentile of the bootstrap diagnostic-value ratio above 0.9997 | Output bundle 03 |
| 4 of 56 and 7 of 55 represented-family test agents match a reference agent on all 500 candidate menus | content-freeze check of the parent pipeline |

The same holds for every number in the parts of the Technical Supplement that
were already in the reviewed version (for example the duplicated reference
agents, the bootstrap deviations, the overlap medians and the suite-reproduction
rates): the parent pipeline writes them to its Output bundles, which are
regenerated and not shipped. The provider billing totals in the supplement
(tokens and cost per provider) come from the providers' billing records, which
are not in the package; `../benchmark_pipeline/src/rulereveal/content_freeze.py`
lists them as not recomputable.
