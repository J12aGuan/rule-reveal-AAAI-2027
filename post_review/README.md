# Post-review analyses (camera-ready additions)

This directory holds everything that was added to the paper and the Technical
Supplement after review. The pipeline in the parent directory is the submitted
package, unchanged: it still regenerates the menu banks, the agent populations,
the experiment grid and the submitted paper deliverables.

Two things are important before using this layer.

1. **Language-model values.** The parent pipeline (Output bundle 04 and
   `EXPECTED_RESULTS.json`) reproduces the language-model numbers of the
   *submitted* paper, which scored the harness's repaired actions (for example
   an abstained error of 0.338). The camera-ready paper applies the stated
   invalid-action rule instead (0.400). The corrected values come from
   `llm_invalid_rule/`, not from the parent pipeline. Nothing else in the
   parent pipeline is superseded.
2. **New observations.** The only new observations are the language-model
   calls of 28 October 2026 in `llm_october_repeats/`. Every other table here
   is a new analysis of the data collected for the submission. No file in this
   directory enters benchmark selection, calibration, or any number produced
   by the parent pipeline.

`STATEMENT_MAP.md` lists, for every statement added to the paper or the
supplement, the file that holds the number and the script that wrote it.

## Layout

```
README.md                  this file
STATEMENT_MAP.md           added statement -> result file -> script
selector_analyses/         one predictor on the suites of seven selectors,
                           separated deployment samples, candidate-bank and
                           mixture controls, cutoff audit, design-objective
                           scale, external algorithms by selector, tie handling
  analysis/                the analysis code (evaluator.py, selection.py and
                           one script per analysis, with unit tests)
  reproduce.py             the entry point that ran them
  results/rebuttal_20261027/   the result tables
family_library_analyses/   leave-one-family-out, library size, distance to the
                           library and the proximity-bound check, score
                           aliasing, and an independent second implementation
                           of the selector analyses
  scripts/                 the analysis code
  N0/                      family registry, test roster, fold eligibility
  N1/                      leave-one-family-out (with the size-matched and
                           fixed-suite variants, and finer family folds)
  N2/                      library size, nearest-reference distance,
                           proximity-bound check
  N3/                      language-model attrition and coverage tables
  N4/                      score aliasing
  J1/ ... J5/              the second implementation: cross-selector grid with
                           bootstrap intervals (J1), 100 template splits (J2),
                           bank and mixture controls (J3), cutoff audit (J4),
                           scale diagnostics (J5)
llm_invalid_rule/          rescoring of the language-model collection under
                           the stated invalid-action rule
  scripts/  results/  CORRECTED_TABLE.md
llm_october_repeats/       the 28 October 2026 repeats: every call with its
                           raw reply (provenance_calls_fresh.csv), the
                           analysis tables, and protocol_deviations.md
camera_ready/              the scripts that turn the result tables into the
                           table bodies printed in the paper, those bodies,
                           and Figures 1 and 2 as printed, each with its
                           source data and the script that draws it; the
                           pipeline schematic of the Technical Supplement
                           (schematic/) and its script
tools/make_sha256sums.py   regenerates ../SHA256SUMS after any edit
tools/make_working_root.py unpacks the regenerated store into the folder
                           layout the analysis scripts read
tools/outline_fonts.py     converts the text of a figure PDF to outlines
tools/check_figure_drawing.py  checks that a figure PDF draws exactly the
                           values of its source-data file
```

The two analysis directories are independent implementations by different
authors (script names and docstrings call them by first name: Jiaming for
`selector_analyses/`, Nicholas for `family_library_analyses/` and
`llm_invalid_rule/`). Each reproduces the other's results to floating-point precision; a
single library-size mask differs between them because of an exact tie in
greedy gain that the pipeline breaks by floating-point rounding, and it
changes no reported median.

Folder and file names such as `rebuttal_20261027`, `J1`-`J5` and `N0`-`N4`
are the working labels under which the analyses were run. They are kept
because the scripts refer to them. Status fields such as
`independent_coauthor_signoff: pending` and
`internal_pending_Park_verification` in some scripts and JSON reports are
workflow labels of the same kind: they record the state when a script ran,
before the two implementations were compared, and say nothing about the
published results. In the same way, `selector_analyses/input_manifest.json`
(and `analysis/freeze_inputs.py`, which wrote it) records the address of the
working repository at that time; the code now lives at
<https://github.com/bobalabx/rule-reveal-AAAI-2027>.

The scripts are shipped as they were run, with these exceptions, none of
which changes a computation:

* two paths to development machines were replaced: a fallback in
  `selector_analyses/analysis/test_cutoff_audit.py` (now the package root)
  and the working root in both copies of `llm_repeat_runner.py` (now the
  environment variable `RULEREVEAL_ROOT`, or the folder given on the command
  line, or the current directory);
* comments and printed headings that named individual reviewers were
  removed, as was a hand-written list of review comments at the end of
  `family_library_analyses/scripts/n0_registry_evidence.py`;
* the three table scripts in `camera_ready/scripts/` create their output
  folder.

## What was left out, and how to get it back

To keep the package small, the following are not shipped. All of them are
rewritten by the shipped scripts.

* per-agent prediction tables larger than 2 MB (`*_long.csv`,
  `split_calibration_predictions.csv`, `mixture_reference_distances.csv`);
* the regenerated store of the parent pipeline (Seed, Generated_Input and
  Output bundles), which `REPRODUCIBILITY.md` in the parent directory rebuilds;
* run logs and working notes;
* the runner's own cache files of the October calls (`cache_tier*.jsonl`).
  `llm_october_repeats/provenance_calls_fresh.csv` holds the same 27 fields
  for every call, and `tools/make_working_root.py` writes it back in the
  line-per-call form the scripts read;
* the archive that `selector_analyses/reproduce.py` starts from
  (`sources/RuleReveal_submitted_supplementary.zip`, the package as submitted
  for review; this package is that archive plus `post_review/` and edited
  documents) and the folder of the second implementation that its last stage
  compares with (`family_library_analyses/` is the shipped part of it).

Two files are not written by any script: `family_library_analyses/N4/
literature_scope.csv` is a hand-written table of related methods, and
`family_library_analyses/N3/actual_suite_stability.csv` is a one-line marker
saying that the table it once held was replaced by the 28 October repeats
(`llm_october_repeats/`, which the marker calls `fresh_llm/`).

## Reproducing

1. Regenerate the parent package's store by following `../REPRODUCIBILITY.md`
   sections 1 to 7 (macOS or Linux; see "Platform differences in exact ties"
   below). Nothing below calls a model or needs network access.
2. Working root. The scripts of steps 4 and 5 read one folder that holds the
   unpacked store. Build it once:

   ```bash
   python3 -I tools/make_working_root.py .. <root>
   python3 -I family_library_analyses/scripts/oracle_port.py <root>
   ```

   The header of `make_working_root.py` shows the layout. `oracle_port.py`
   writes the candidate-bank regret of the held-out agents
   (`<root>/results/eval_candidate_regret_*.csv`), which the other scripts
   read. Every script writes below `<root>/results/`; the folders `N0`-`N4`,
   `J1`-`J5` and `llm_invalid_rule/results/` here are copies of those outputs.
3. Selector analyses: `selector_analyses/reproduce.py` drives every step
   (`python3 reproduce.py --list` prints the stages; the commands of each
   stage are in its `stage_*` function; its header gives the running time,
   about two hours on four cores). It
   starts from the archive submitted for review, which is not shipped (see
   above). Without it, copy the regenerated parent package to
   `selector_analyses/supplementary/`, put
   `supplementary/benchmark_pipeline/src` on `PYTHONPATH`, and run the
   commands of each stage from `selector_analyses/`. The results are compared
   with `analysis/compare_results.py`. The 26 unit tests of this layer need
   no store: from `selector_analyses/`, with `../../benchmark_pipeline/src`
   on `PYTHONPATH`, run
   `python3 -m unittest discover -s analysis -p "test_*.py"`.
4. Family, library and aliasing analyses: each script in
   `family_library_analyses/scripts/` is run as `python3 -I <script> <root>`;
   its header names its inputs and outputs. Run them in this order, because
   some read what an earlier one wrote: `n0_registry_evidence.py`;
   `n1_family_exclusion.py`, then `n1_fixed_suite.py` and `n1_aggregate.py`;
   `n2_size_proximity.py`, then `n2_post.py`; `j1_cross_selector.py`, then
   `j1_bootstrap_ci.py`; `j2_multisplit.py <root> 100`; then
   `n2_proximity_j2folds.py` (it reads the split table of `j2_multisplit.py`
   and the distances of `n2_size_proximity.py`) and `prop6_bound_check.py`
   (with one argument; its optional second argument compares with a folder
   that is not shipped); `n3_n4.py`; `j3_bank_mixture.py`; `j4_j5.py`.
5. Language-model correction: run, in order, `n3_invalid_correction.py`,
   `n3_supplement_llm_checks.py`, `n3_invalid_stability.py`,
   `n3_invalid_screening.py <root> <root>/data/04_llm_derived/llm_repetitions.csv`
   and `n3_invalid_final_table.py`, each as
   `python3 -I llm_invalid_rule/scripts/<script> <root>`. They read saved
   responses only: the collection cache and repeat-pass records of
   `../reference_artifacts/Collected_Input/`, the consistency-screen answers
   written by the parent pipeline, and the October call records.
6. Paper tables and figures, from the shipped files alone (this step needs
   no regeneration and runs in seconds):

   ```bash
   python3 -I camera_ready/scripts/make_tables.py  . llm_invalid_rule out/
   python3 -I camera_ready/scripts/make_tables2.py . llm_invalid_rule out/
   python3 -I camera_ready/scripts/make_tables3.py selector_analyses/results/rebuttal_20261027 out/
   python3 -I camera_ready/scripts/merge_cross.py out/
   python3 -I camera_ready/scripts/draw_figures.py --out out/ \
       --efficiency-data camera_ready/figure1/fig_efficiency_source_data.json \
       --novelty-data camera_ready/figure2/fig_outoflibrary_source_data.json
   ```

   The table files written to `out/` are byte-identical to
   `camera_ready/table_bodies/` (`main_cross_selector.tex` and
   `main_family_removal.tex` are the bodies of Tables 1 and 2 of the paper),
   and the two figure PDFs draw the same picture as
   `camera_ready/figure1/fig_efficiency.pdf` and
   `camera_ready/figure2/fig_outoflibrary.pdf`: with the same font files
   their uncompressed page content is identical, while the PDF bytes can
   differ between machines (see "Figures" below). The two source-data files themselves come
   from the parent pipeline's Output bundle 02: `make_fig1_source_data.py`
   collects the Figure 1 values (budget curves, and the wrong-regime ratios
   of `family_library_analyses/J3/`, checked against the bundle's canonical
   ratio), and `render_fig2_camera_ready.py` replaces the language-model rows
   of the pipeline's Figure 2 source data with the values of
   `llm_invalid_rule/results/n3_invalid/agents.csv`. Each header gives the
   arguments.

   `python3 -I camera_ready/scripts/make_schematic.py out/` writes the
   pipeline schematic of the Technical Supplement, which is also the image at
   the top of the main `README.md`. It draws no data, and its two files
   render pixel for pixel like those in `camera_ready/schematic/` under the
   same plotting library.

## The October 2026 repeats

`llm_october_repeats/provenance_calls_fresh.csv` holds every decision with
the raw reply, token counts, latency and the full attempt transcript. The
calls used the same dated model identifiers, prompts, decoding settings,
token limits, parser and single format retry as the original collection.
Three sets of calls are recorded and kept apart: seven repeats of the 19
analyzed configurations on three eight-menu suites; a single completing
pass for the 11 configurations that had passed screening without completing
the original collection; and five deliberative configurations with a
4,000-token response limit, which are different agents. Only the first set
is summarized in the main paper, which also states the outcome of the
second.

`protocol_deviations.md` records two limitations. The seven repeats of a cell
were sent back to back (they span a median of two seconds, within one
29-minute run) and not in randomized blocks, so they cannot reveal drift and
may overstate stability. Ties for the modal action were resolved by a fixed rule
that changed no result. The runner, `family_library_analyses/scripts/
llm_repeat_runner.py`, reads provider keys from environment variables only;
no key is stored anywhere in this package. No reproduction step runs it:
in live mode it makes paid calls to the providers, and new replies need not
equal the saved ones.

## Platform differences in exact ties

Some scheduling agents have exact ties between equally good actions, and the
floating-point library of the machine decides a few of them
(`../benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`). The analyses in this
directory were run on an x86-64 Linux build; the submitted paper's matrices
were built on Apple silicon. For that reason
`selector_analyses/results/rebuttal_20261027/reproduction_check.csv` records
four checks as failed: the payload checksum of the regenerated core matrices
and the three checks that bind the preserved tie witness to it. They describe
this platform difference and nothing else. `tie_lane_sensitivity/` in the same
folder repeats the selector comparison with both builds: 33 of 36 suites are
identical and no error differs by more than 1.2e-5 (the largest case:
unweighted disagreement in shifted scheduling is 0.001367 on the Linux build,
which the paper prints, and 0.001355 on the macOS build, so the printed margin
of 0.0004 over RuleReveal would be 0.0003 there).
Regret, and every quantity computed from regret alone, is the same on both.

A clean-room rerun of this package on a third machine (x86-64, December 2026)
gave the same core-matrix payload and tie-structure checksums as the Linux
build recorded in `selector_analyses/input_manifest.json`. From them it
reproduced, byte for byte or up to line endings: all 14 files of
`llm_invalid_rule/results/`; 39 of the 48 files of `N0`-`N4` and `J1`-`J5`
(two of the others are not written by a script, and seven belong to scripts
that the rerun did not execute); and 66 of the 75 selector result files (six
of the others are reports that embed timestamps, paths or input checksums,
two are figure files, and `reproduction_check.csv` was not regenerated). No
regenerated table differed from the shipped one.

## Figures

Figures 1 and 2 of the paper are drawn by `camera_ready/scripts/draw_figures.py`
from the two source-data files, with ReportLab (5.0.0 among the pinned
packages). The AAAI formatting rules ask for lettering of at least nine points
inside figures, a contrast ratio above 4.5:1, and figures that can be read
when printed in greyscale. The canvas is exactly as wide as the text block
(7.0 in), so the files are placed at their natural size, and the script stops
if a label is smaller than 9 pt or leaves the canvas. The three colours used
for lettering and lines have a contrast with white of more than 7:1, and the
curves of a panel differ in line style and marker as well as in colour.

* Figure 1: panels A and B plot the residual ambiguity of random selection
  (mean of 100 suites, with a band of one standard error), unweighted
  selection and RuleReveal at every budget from 1 to 16 under shifted
  deployment weights, on one logarithmic scale for both panels, with markers
  at 4, 8 and 16 menus. Panel C plots, at 4, 8 and 16 menus, the ambiguity
  left by the matched-weight suite divided by that left by the shifted-weight
  suite, both under shifted weights.
* Figure 2: panel A is a table of counts. For each population it prints how
  many agents differ from their closest reference on 0, 1, ..., 8 of the eight
  menus (signature novelty times eight), a rule at the calibrated cutoff, and
  the number of agents accepted. Panel B plots the mean absolute error of the
  accepted agents against the share accepted, at each distinct acceptance
  level, with whiskers of one standard error where two or more agents are
  accepted.

The lettering is Arial, embedded as TrueType subsets; there is no Type 3 and
no CID font, so these two files need no conversion to outlines. The script
looks for Arial in its usual place on macOS and Windows and for Liberation
Sans on Linux; `--regular` and `--bold` name other font files. With Arial, the
page content of both files is byte for byte the content of the figures
embedded in the paper's PDF (checked with the copies here, drawn on Windows
with ReportLab 5.0.0). The bytes of a whole file also depend on the font file
it embeds, so they can differ between machines.

`tools/check_figure_drawing.py fig1|fig2 <figure.pdf> <source data.json>`
checks a figure PDF against its source data without using the drawing script.
It locates every axis by its frame and tick marks, fits the map from data to
page coordinates to the tick marks and the numbers printed beside them, and
then requires every vertex of every curve, every corner of the shaded bands,
every marker and every whisker to equal the source value through that map
(largest distance for the two files here: 0.0001 pt). It also checks that
legend entries and the labels beside the curves name the right series, and it
recomputes every count, every "accepted n of N" and the position of the cutoff
rule in panel A of Figure 2 from the per-agent rows. It passes for the two
files here and fails when a value in the source data is altered.

The submitted paper's figures were drawn by the pipeline's own plotting code
on a canvas wider than the page, so that their lettering was printed at 4 to
7 pt; `render_fig2_camera_ready.py` still writes Figure 2 in that style, as
`fig_outoflibrary_pipeline_style.pdf`, when it rebuilds the source data. The
values are the same. The present Figure 2 shows the novelty of each population
as counts in a table where the submitted figure used bubbles.

The schematic of the Technical Supplement is drawn with the plotting library
(matplotlib 3.10.9), whose PDF output embeds CID fonts, which the formatting
rules do not accept. `tools/outline_fonts.py <in.pdf> <out.pdf>` converts the
text of such a file to outlines and checks that the page size is unchanged and
that no font remains; the drawing itself is not altered. The copy in
`camera_ready/schematic/` is the output before this conversion. Both tools
need PyMuPDF, which is not among the pipeline's requirements.
