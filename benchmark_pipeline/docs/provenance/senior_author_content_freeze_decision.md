# Senior-author decision: repeat-pass re-scoping

Recorded verbatim. This is the authority for the five withdrawn claims in
`result_manifest.csv` (`verified_yes_no = withdrawn`) and for the
5 -> 4 correction. Kept here so the withdrawal is traceable to a decision
rather than appearing as an unexplained gap.

**Date:** 2026-07-28
**From:** the senior author
**Context:** replying to `FOR_SENIOR_AUTHOR_repeat_pass_decision.md` (filename redacted to role), which set out the
verified stability figures, the menu-suite mismatch, and the two options.

---

> Yes, let's do Option 1. Please do not rerun the LLM collection. Please remove the
> claims that require consensus signatures on the actual matched/action-selected
> case-study suite, like the r=0.98 novelty correlation, unchanged 84% abstention
> share, median novelty six under consensus, max novelty change of one, and the
> 0.040 to 0.022 prediction-error comparison. Also revise any sentences saying the
> repeat pass was used to assess consensus novelty/abstention/prediction --> frame it
> simply as a response-stability analysis for the LLM agents. And yes, please correct
> 5 of 15 -> 4 of 15. Use the same convention as elsewhere in the paper (an
> unparseable response counts as an explicit invalid action). Please state that
> convention once where the literal-identity calculation is described.
>
> Also, thanks for flagging the same-budget score baseline! We should preserve those
> results exactly in the freeze package. I do still think the result is consistent
> with the paper's core contribution --> RuleReveal is about selecting diagnostic
> menus that preserve deployment-relevant behavioral distinctions, and the theory
> shows that scores can fail to preserve those distinctions, not that action-based
> prediction must dominate score-based prediction in every empirical population. I
> can do the reframing.

---

## How this decision is implemented

The copy-ready snippets shipped to the author are in
`RuleReveal_Repeat_Pass_Replacement_Packet_v4_2026-07-28` (S1--S8). The
`MANUSCRIPT_PATCH_*` file cited below is this repository's internal record of the
same edits, not a second thing to apply.

| Instruction | Where |
|---|---|
| Option 1, no re-collection | `WITHDRAWAL_DECISION` in `rulereveal.content_freeze` |
| Remove the five consensus claims | `WITHDRAWN_MANUSCRIPT_CLAIMS`; prose in `MANUSCRIPT_PATCH_repeat_pass.md` edits 2, 3, 4, 6 |
| Reframe as response stability | `MANUSCRIPT_PATCH_repeat_pass.md` edits 1, 3, 4 |
| 5 -> 4, unparseable = invalid action, stated once | `MANUSCRIPT_PATCH_repeat_pass.md` edit 5 |
| Preserve the score-baseline results exactly | `score_baseline.csv`, unchanged; his position recorded in the Task 1 section of `content_freeze_summary.md` |
| He does the Task 1 reframing | no repository action; Task 1 is no longer a blocking item |
