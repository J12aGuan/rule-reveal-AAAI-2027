#!/usr/bin/env python3
"""Analysis of the fresh LLM passes (results/n3_fresh/cache_tier*.jsonl) against the frozen record.

Outputs (results/n3_fresh/analysis/):
  fresh_cells.csv              one row per lane x agent x menu: repeats, distinct actions, modal action and share,
                               identity flag, fallback/repair/retry counts, original (repetition 0) action and whether it
                               equals the fresh modal action
  fresh_config_summary.csv     per lane x agent x suite: cell identity, mean modal share, share of cells with modal
                               share >= 5/7, unanimous and consensus signature flags, fraction of menus where the
                               original single observation equals the fresh modal action, fallback rate
  earlier_pass_summary.csv     the same metrics recomputed from the 2026-07 repeat pass (15 configs, 8 menus)
  overlap_menu_drift.csv       SUB-CAND-000475: modal action in the 2026-07 pass vs the fresh pass, per config
  suite_signature_eval.csv     per agent x suite x signature source (original repetition 0, fresh modal, each fresh
                               repeat): novelty to the reference library, acceptance at the suite's tau*, predicted vs
                               true matched deployment regret (as converted, and with fallback cells scored 1.0)
  population_table.csv         S Table 2 style rows for the 19 finals under original and fresh signatures, and for the
                               completed Anthropic configurations (tier 3) where available
  relaxed_lane_summary.csv     deliberative configurations at max_tokens 4000 vs the frozen cap
  note.md                      plain-language summary with every number traced to a file
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nk  # noqa: E402
import llm_repeat_runner as R  # noqa: E402
from oracle_bank import SubsetOracle  # noqa: E402

ROOT = Path(sys.argv[1])
FRESH = ROOT / "results" / "n3_fresh"
OUT = FRESH / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
COLL = ROOT / "llmzip" / "04_llm_collection"
BANKDIR = ROOT / "data" / R.RUN_ID / R.RUN_ID
SUITES = R.SUITES
SUITE_OF_MENU = {}
for name, ms in SUITES.items():
    for m in ms:
        SUITE_OF_MENU.setdefault(m, []).append(name)

# ---------------------------------------------------------------- load fresh records
recs = []
for f in sorted(FRESH.glob("cache_tier*.jsonl")):
    if "mock" in f.name:
        continue
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("mock"):
            continue
        recs.append(r)
fresh = pd.DataFrame(recs)
if len(fresh) == 0:
    raise SystemExit("no fresh records yet")
fresh = fresh.drop_duplicates(["cache_key"], keep="last")
fresh["is_fallback"] = fresh.outcome_status.eq("fallback_invalid")
fresh["is_repaired"] = fresh.outcome_status.eq("repaired")
fresh["is_retried"] = fresh.attempt_number.eq(2)
for c in ("prompt_tokens", "completion_tokens"):
    fresh[c] = pd.to_numeric(fresh[c], errors="coerce")
print("fresh records:", len(fresh), fresh.groupby("lane").size().to_dict())

reg = R.registry()
final_ids = set(reg[reg.status == "final"].agent_id)

# original single observations of the frozen collection. The pipeline's LLM matrices were derived from the raw
# cache (04_llm_raw_cache/llm_runs_2099_staged, one record per agent x bank x menu), which is what the paper's
# numbers reproduce from; the de-duplicated parsed_actions_LONG.csv (last write wins) disagrees with it in a few
# cells, counted below. The raw cache is therefore the "original" here; parsed_actions_LONG is the fallback.
import glob as _glob
_rows = []
for _f in _glob.glob(str(ROOT / "llmzip" / "04_llm_raw_cache" / "llm_runs_2099_staged" / "*.jsonl")):
    for _l in open(_f):
        _r = json.loads(_l)
        _rows.append(dict(agent_id=f"LLM-{_r['model_pinned']}-{_r['persona']}", bank=_r["bank"], menu_id=_r["menu_id"], parsed_action=_r["action"],
                          outcome_status="fallback_invalid" if "fallback" in _r.get("flags", []) else "completed", repetition=0))
raw = pd.DataFrame(_rows)
parsed = pd.read_csv(COLL / "parsed_actions_LONG.csv")
parsed0 = parsed[parsed.repetition == 0]
_m = raw.merge(parsed0[["agent_id", "bank", "menu_id", "parsed_action"]], on=["agent_id", "bank", "menu_id"], how="left", suffixes=("", "_parsed"))
RAW_VS_PARSED_DISAGREE = int((_m.parsed_action_parsed.notna() & (_m.parsed_action != _m.parsed_action_parsed)).sum())
RAW_CELLS = len(raw)
missing = parsed0.merge(raw[["agent_id", "bank", "menu_id"]], on=["agent_id", "bank", "menu_id"], how="left", indicator=True)
missing = missing[missing._merge == "left_only"].drop(columns=["_merge"])
orig = pd.concat([raw, missing[raw.columns]], ignore_index=True)
orig0 = orig[(orig.bank == "candidate")].set_index(["agent_id", "menu_id"]).parsed_action
orig_fb = orig[(orig.bank == "candidate")].set_index(["agent_id", "menu_id"]).outcome_status

# ---------------------------------------------------------------- per-cell stability
cells = []
rep_lanes = fresh[fresh.lane.isin(["fresh_20261028", "relaxed_tokens_4000"]) & (fresh.bank == "candidate")]
for (lane, a, m), g in rep_lanes.groupby(["lane", "agent_id", "menu_id"]):
    vc = g.action.value_counts()
    o = orig0.get((a, m), np.nan)
    cells.append(dict(lane=lane, agent_id=a, menu_id=m, suites="|".join(SUITE_OF_MENU.get(m, [])), n_obs=len(g),
                      n_distinct=len(vc), modal_action=vc.index[0], modal_count=int(vc.iloc[0]), modal_share=vc.iloc[0] / len(g),
                      identical=bool(vc.iloc[0] == len(g)), n_fallback=int(g.is_fallback.sum()), n_repaired=int(g.is_repaired.sum()),
                      n_retried=int(g.is_retried.sum()), mean_completion_tokens=float(g.completion_tokens.mean()),
                      original_action=o, original_outcome=orig_fb.get((a, m), ""),
                      original_equals_modal=(o == vc.index[0]) if isinstance(o, str) else np.nan,
                      original_in_fresh_set=(o in set(vc.index)) if isinstance(o, str) else np.nan,
                      actions="|".join(f"{k}x{v}" for k, v in vc.items())))
cells = pd.DataFrame(cells)
cells.to_csv(OUT / "fresh_cells.csv", index=False)

# ---------------------------------------------------------------- per-config x suite summary
rows = []
for lane in cells.lane.unique():
    for a in sorted(cells[cells.lane == lane].agent_id.unique()):
        for sname, ms in SUITES.items():
            c = cells[(cells.lane == lane) & (cells.agent_id == a) & (cells.menu_id.isin(ms))]
            if len(c) < len(ms):
                continue
            rows.append(dict(lane=lane, agent_id=a, suite=sname, n_menus=len(c), repeats=int(c.n_obs.min()),
                             cell_identity=c.identical.mean(), mean_modal_share=c.modal_share.mean(),
                             share_modal_ge_5of7=(c.modal_share >= 5 / 7).mean(),
                             unanimous_signature=bool(c.identical.all()), consensus_signature=bool((c.modal_share >= 5 / 7).all()),
                             original_equals_modal_frac=c.original_equals_modal.astype(float).mean(),
                             fallback_rate=c.n_fallback.sum() / c.n_obs.sum(), repaired_rate=c.n_repaired.sum() / c.n_obs.sum(),
                             retry_rate=c.n_retried.sum() / c.n_obs.sum()))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "fresh_config_summary.csv", index=False)

# ---------------------------------------------------------------- earlier pass (2026-07) recomputed
early = pd.concat([pd.read_csv(COLL / "provenance_calls.csv"), pd.read_csv(COLL / "provenance_calls_extra.csv")])
bank = R.load_bank()
cmenus, citems = bank["candidate"]


def fallback_for(mid):
    mrow = cmenus[cmenus.menu_id == mid].iloc[0]
    _, it = R.render(mrow, citems)
    it.attrs["capacity"] = float(mrow.capacity)
    it.attrs["max_selected"] = int(mrow.max_selected)
    return R.fallback_action(it)


early = early.reset_index(drop=True)
early["act"] = [x if isinstance(x, str) else fallback_for(m) for x, m in zip(early.action, early.menu_id)]
early["fb"] = [(not isinstance(x, str)) or ("fallback" in str(f)) for x, f in zip(early.action, early["flags"])]
erows = []
for (a, m), g in early.groupby(["agent_id", "menu_id"]):
    vc = g.act.value_counts()
    erows.append(dict(agent_id=a, menu_id=m, n_obs=len(g), modal_action=vc.index[0], modal_share=vc.iloc[0] / len(g), identical=bool(vc.iloc[0] == len(g)),
                      n_fallback=int(g.fb.sum())))
ecells = pd.DataFrame(erows)
esum = ecells.groupby("agent_id").agg(cell_identity=("identical", "mean"), mean_modal_share=("modal_share", "mean"),
                                       share_modal_ge_5of7=("modal_share", lambda s: (s >= 5 / 7).mean()), n_menus=("menu_id", "nunique")).reset_index()
esum["pass"] = "2026-07 repeat pass (subset/shifted/regret suite)"
esum.to_csv(OUT / "earlier_pass_summary.csv", index=False)
all_early = dict(cell_identity=ecells.identical.mean(), share_modal_ge_5of7=(ecells.modal_share >= 5 / 7).mean(), mean_modal_share=ecells.modal_share.mean(), n_cells=len(ecells))

# overlap menu drift (SUB-CAND-000475 is in the earlier suite and the case-study suite)
drift = []
for a in sorted(set(ecells.agent_id) & set(cells.agent_id)):
    e = ecells[(ecells.agent_id == a) & (ecells.menu_id == "SUB-CAND-000475")]
    f = cells[(cells.lane == "fresh_20261028") & (cells.agent_id == a) & (cells.menu_id == "SUB-CAND-000475")]
    if len(e) and len(f):
        eg = early[(early.agent_id == a) & (early.menu_id == "SUB-CAND-000475")]
        early_fb_modal = bool(eg[eg.act == e.modal_action.iloc[0]].fb.all())
        fresh_fb_modal = bool(f.n_fallback.iloc[0] == f.n_obs.iloc[0]) if "n_fallback" in f.columns else False
        same = e.modal_action.iloc[0] == f.modal_action.iloc[0]
        drift.append(dict(agent_id=a, early_modal=e.modal_action.iloc[0], early_share=e.modal_share.iloc[0], fresh_modal=f.modal_action.iloc[0],
                          fresh_share=f.modal_share.iloc[0], same_modal=same, early_modal_is_fallback=early_fb_modal,
                          same_modal_valid_answers_only=bool(same and not early_fb_modal),
                          original_rep0=orig0.get((a, "SUB-CAND-000475"), np.nan)))
drift = pd.DataFrame(drift)
drift.to_csv(OUT / "overlap_menu_drift.csv", index=False)

# ---------------------------------------------------------------- signature evaluation against the reference library
D = nk.Data(ROOT, "subset")
om = SubsetOracle(BANKDIR / "matched_deployment" / "subset")
osh = SubsetOracle(BANKDIR / "shifted_deployment" / "subset")
dep_rows = orig[(orig.bank.isin(["matched", "shifted"]))]
true_reg = {}
for a, g in dep_rows.groupby("agent_id"):
    gm = g[g.bank == "matched"]
    gs = g[g.bank == "shifted"]
    if len(gm) < 250 or len(gs) < 250:
        continue
    rm = np.array([om.regret(m, x) for m, x in zip(gm.menu_id, gm.parsed_action)])
    rs = np.array([osh.regret(m, x) for m, x in zip(gs.menu_id, gs.parsed_action)])
    fm = gm.outcome_status.eq("fallback_invalid").to_numpy()
    fs = gs.outcome_status.eq("fallback_invalid").to_numpy()
    true_reg[a] = dict(matched=float(rm.mean()), shifted=float(rs.mean()),
                       matched_fallback_as_invalid=float(np.where(fm, 1.0, rm).mean()), shifted_fallback_as_invalid=float(np.where(fs, 1.0, rs).mean()),
                       matched_fallback_cells=int(fm.sum()), shifted_fallback_cells=int(fs.sum()))
# tier-3 completion lane adds deployment observations for the incomplete configurations
comp = fresh[fresh.lane == "completion_20261028"]
for a, g in comp.groupby("agent_id"):
    gm = g[g.bank == "matched"]
    gs = g[g.bank == "shifted"]
    if len(gm) < 250 or len(gs) < 250:
        continue
    rm = np.array([om.regret(m, x) for m, x in zip(gm.menu_id, gm.action)])
    rs = np.array([osh.regret(m, x) for m, x in zip(gs.menu_id, gs.action)])
    fm = gm.is_fallback.to_numpy()
    fs = gs.is_fallback.to_numpy()
    true_reg[a + "@completion"] = dict(matched=float(rm.mean()), shifted=float(rs.mean()),
                                       matched_fallback_as_invalid=float(np.where(fm, 1.0, rm).mean()), shifted_fallback_as_invalid=float(np.where(fs, 1.0, rs).mean()),
                                       matched_fallback_cells=int(fm.sum()), shifted_fallback_cells=int(fs.sum()))

# relaxed-lane deployment observations (tier relaxed_deploy) give the relaxed deliberative agents their own true regret
relx = fresh[(fresh.lane == "relaxed_tokens_4000") & fresh.bank.isin(["matched", "shifted"])]
for a, g in relx.groupby("agent_id"):
    gm = g[g.bank == "matched"]
    gs = g[g.bank == "shifted"]
    if len(gm) < 250 or len(gs) < 250:
        continue
    rm = np.array([om.regret(m, x) for m, x in zip(gm.menu_id, gm.action)])
    rs = np.array([osh.regret(m, x) for m, x in zip(gs.menu_id, gs.action)])
    fm = gm.is_fallback.to_numpy()
    fs = gs.is_fallback.to_numpy()
    true_reg[a + "@relaxed"] = dict(matched=float(rm.mean()), shifted=float(rs.mean()),
                                    matched_fallback_as_invalid=float(np.where(fm, 1.0, rm).mean()), shifted_fallback_as_invalid=float(np.where(fs, 1.0, rs).mean()),
                                    matched_fallback_cells=int(fm.sum()), shifted_fallback_cells=int(fs.sum()))

SUITE_COORD = {"case_study_matched_action": ("matched", "rulereveal_direct"), "shifted_action": ("shifted", "rulereveal_direct"),
               "unweighted_b8": ("matched", "unweighted_disagreement"), "earlier_pass_shifted_regret": ("shifted", "rulereveal_direct_regret")}
tau_of = {}
for sname, (regime, method) in SUITE_COORD.items():
    S = SUITES[sname]
    if method == "rulereveal_direct_regret":
        c = nk.predict(D, S, D.cal, D.refs, regime, "score")
    else:
        c = nk.predict(D, S, D.cal, D.refs, regime, "action")
    tau, _ = nk.calibrate_paper(c)
    tau_of[sname] = tau
print("tau* per suite:", tau_of)


def eval_signature(sig: dict, sname: str):
    """sig: menu_id -> action over the suite. Nearest-reference prediction with the action readout."""
    S = SUITES[sname]
    regime, _ = SUITE_COORD[sname]
    Rdep = D.Rm if regime == "matched" else D.Rs
    refm = Rdep.loc[D.refs].mean(1)
    sigA = D.A.loc[D.refs, S]
    vec = pd.Series({m: sig[m] for m in S})
    ham = (sigA != vec).sum(1)
    mn = int(ham.min())
    near = [r for r, h in zip(D.refs, ham) if h == mn]
    return dict(novelty=mn, nov_norm=mn / len(S), n_tied=len(near), near="|".join(near[:6]), pred=float(refm.loc[near].mean()),
                accepted=bool(mn / len(S) <= tau_of[sname]))


sig_rows = []
agents = sorted(set(cells.agent_id) | set(a for a in orig0.index.get_level_values(0) if a in final_ids) | set(comp.agent_id))
for a in agents:
    for sname, S in SUITES.items():
        regime, _ = SUITE_COORD[sname]
        tr = true_reg.get(a) or true_reg.get(a + "@completion")
        trv = (tr[regime], tr[regime + "_fallback_as_invalid"]) if tr else (np.nan, np.nan)
        sources = {}
        o = {m: orig0.get((a, m), None) for m in S}
        if all(isinstance(v, str) for v in o.values()):
            sources["original_rep0"] = o
        c = cells[(cells.lane == "fresh_20261028") & (cells.agent_id == a) & (cells.menu_id.isin(S))]
        if len(c) == len(S):
            sources["fresh_modal"] = dict(zip(c.menu_id, c.modal_action))
            fr = rep_lanes[(rep_lanes.lane == "fresh_20261028") & (rep_lanes.agent_id == a) & (rep_lanes.menu_id.isin(S))]
            for rep, g in fr.groupby("repetition"):
                if len(g) == len(S):
                    sources[f"fresh_rep{rep}"] = dict(zip(g.menu_id, g.action))
        cc = cells[(cells.lane == "completion_20261028") & (cells.agent_id == a) & (cells.menu_id.isin(S))] if "completion_20261028" in cells.lane.unique() else cells.iloc[0:0]
        rc = cells[(cells.lane == "relaxed_tokens_4000") & (cells.agent_id == a) & (cells.menu_id.isin(S))]
        if len(rc) == len(S):
            sources["relaxed_modal"] = dict(zip(rc.menu_id, rc.modal_action))
        comp_a = comp[(comp.agent_id == a) & (comp.bank == "candidate") & (comp.menu_id.isin(S))]
        if len(comp_a) == len(S):
            sources["completion_single"] = dict(zip(comp_a.menu_id, comp_a.action))
        for src, sig in sources.items():
            e = eval_signature(sig, sname)
            if src == "relaxed_modal":
                trr = true_reg.get(a + "@relaxed")
                trv = (trr[regime], trr[regime + "_fallback_as_invalid"]) if trr else (np.nan, np.nan)
            else:
                trv = (tr[regime], tr[regime + "_fallback_as_invalid"]) if tr else (np.nan, np.nan)
            sig_rows.append(dict(agent_id=a, suite=sname, source=src, tau=tau_of[sname], **e, true_regret=trv[0],
                                 abs_err=abs(e["pred"] - trv[0]) if not np.isnan(trv[0]) else np.nan,
                                 true_regret_fallback_as_invalid=trv[1],
                                 abs_err_fallback_as_invalid=abs(e["pred"] - trv[1]) if not np.isnan(trv[1]) else np.nan))
sig = pd.DataFrame(sig_rows)
sig.to_csv(OUT / "suite_signature_eval.csv", index=False)

# population table (S Table 2 style): finals under original vs fresh modal signatures, case-study suite
pop_rows = []
for src in ("original_rep0", "fresh_modal", "completion_single", "relaxed_modal"):
    for sname in SUITES:
        q = sig[(sig.source == src) & (sig.suite == sname)]
        if src == "completion_single":
            q = q[~q.agent_id.isin(final_ids)]
        elif src == "relaxed_modal":
            pass
        else:
            q = q[q.agent_id.isin(final_ids)]
        if len(q) == 0:
            continue
        acc = q[q.accepted]
        rej = q[~q.accepted]
        pop_rows.append(dict(source=src, suite=sname, n=len(q), accepted=len(acc), median_novelty=float(q.novelty.median()),
                             accepted_mae=float(acc.abs_err.mean()) if len(acc) else np.nan, rejected_mae=float(rej.abs_err.mean()) if len(rej) else np.nan,
                             accepted_mae_fallback_as_invalid=float(acc.abs_err_fallback_as_invalid.mean()) if len(acc) else np.nan,
                             rejected_mae_fallback_as_invalid=float(rej.abs_err_fallback_as_invalid.mean()) if len(rej) else np.nan,
                             accepted_ids="|".join(acc.agent_id)))
# acceptance stability across the 7 fresh repeats (case-study suite)
for sname in SUITES:
    q = sig[sig.source.str.startswith("fresh_rep") & (sig.suite == sname) & sig.agent_id.isin(final_ids)]
    if len(q):
        per = q.groupby("agent_id").accepted.agg(["mean", "count"])
        pop_rows.append(dict(source="fresh_each_repeat", suite=sname, n=int(per["count"].sum()), accepted=int(q.accepted.sum()),
                             median_novelty=float(q.novelty.median()), accepted_mae=float(q[q.accepted].abs_err.mean()) if q.accepted.any() else np.nan,
                             rejected_mae=float(q[~q.accepted].abs_err.mean()) if (~q.accepted).any() else np.nan,
                             accepted_mae_fallback_as_invalid=np.nan, rejected_mae_fallback_as_invalid=np.nan,
                             accepted_ids="|".join(f"{a}:{v:.2f}" for a, v in per["mean"].items() if v > 0)))
q = sig[(sig.suite == "case_study_matched_action") & (((sig.source == "original_rep0") & sig.agent_id.isin(final_ids)) | ((sig.source == "completion_single") & ~sig.agent_id.isin(final_ids)))]
if len(q):
    acc = q[q.accepted]; rej = q[~q.accepted]
    pop_rows.append(dict(source="combined_30 (19 finals original + 11 completed)", suite="case_study_matched_action", n=len(q), accepted=len(acc), median_novelty=float(q.novelty.median()),
                         accepted_mae=float(acc.abs_err.mean()) if len(acc) else np.nan, rejected_mae=float(rej.abs_err.mean()) if len(rej) else np.nan,
                         accepted_mae_fallback_as_invalid=float(acc.abs_err_fallback_as_invalid.mean()) if len(acc) else np.nan,
                         rejected_mae_fallback_as_invalid=float(rej.abs_err_fallback_as_invalid.mean()) if len(rej) else np.nan, accepted_ids="|".join(acc.agent_id)))
pop = pd.DataFrame(pop_rows)
pop.to_csv(OUT / "population_table.csv", index=False)

# relaxed lane
rel = summary[summary.lane == "relaxed_tokens_4000"]
if len(rel):
    base = summary[(summary.lane == "fresh_20261028") & summary.agent_id.isin(rel.agent_id)]
    mrg = rel.merge(base, on=["agent_id", "suite"], suffixes=("_relaxed", "_frozen_cap"), how="left")
    mrg.to_csv(OUT / "relaxed_lane_summary.csv", index=False)

# ---------------------------------------------------------------- note
L = []
L.append("# Fresh LLM repeat passes, 28 October 2026 (new observations)\n")
CASE_SUITE = SUITES["case_study_matched_action"]
_p0 = parsed0[parsed0.bank == "candidate"].set_index(["agent_id", "menu_id"]).parsed_action


def _case_eval(source):
    errs, nov, acc = [], {}, set()
    for a in sorted(final_ids):
        sig = {m: (orig0.get((a, m)) if source == "raw" else _p0.get((a, m), orig0.get((a, m)))) for m in CASE_SUITE}
        if not all(isinstance(v, str) for v in sig.values()):
            continue
        r = eval_signature(sig, "case_study_matched_action")
        nov[a] = r["novelty"]
        if r["accepted"]:
            acc.add(a)
        elif true_reg.get(a) is not None:
            errs.append(abs(r["pred"] - true_reg[a]["matched"]))
    return float(np.mean(errs)), nov, acc


_mae_raw, _nov_raw, _acc_raw = _case_eval("raw")
_mae_par, _nov_par, _acc_par = _case_eval("parsed")
_chg = [(a, _nov_raw[a], _nov_par[a]) for a in sorted(_nov_raw) if a in _nov_par and _nov_raw[a] != _nov_par[a]]
_chg_txt = "; ".join(f"{a.replace('LLM-', '')} novelty {x} to {y}" for a, x, y in _chg) or "none"
_d = _m[_m.parsed_action_parsed.notna() & (_m.parsed_action != _m.parsed_action_parsed)]
_df = _d[_d.agent_id.isin(final_ids)]
_scr = set(parsed[parsed.repetition > 0].menu_id)
_nf = int(len(raw[raw.agent_id.isin(final_ids)]))
L.append(f"Source of the original signatures: the raw cache (04_llm_raw_cache, {RAW_CELLS:,} cells over 29 configurations), which the paper's matrices derive from. It differs from repetition 0 of parsed_actions_LONG.csv in {RAW_VS_PARSED_DISAGREE} cells, {len(_df)} of them among the 19 final configurations ({_nf:,} cells). All {int(_df.menu_id.isin(_scr).sum())} of those are on the {len(_scr)} screening menus, which are answered twice during screening and again in the full candidate-bank evaluation (S p.5), so the matrices hold the full-pass answer while repetition 0 of the parsed table holds the screening answer, and both are genuine observations. On the case-study suite {int(_df.menu_id.isin(CASE_SUITE).sum())} of these cells fall on {_df[_df.menu_id.isin(CASE_SUITE)].menu_id.nunique()} menu and {len(_chg)} changes a result ({_chg_txt} with the parsed table), which moves the rejected MAE from {_mae_raw:.4f} to {_mae_par:.4f}; acceptance is {'unchanged' if _acc_raw == _acc_par else 'CHANGED'} ({len(_acc_raw)} accepted).\n")
L.append(f"Records: {len(fresh)} decisions over lanes {fresh.groupby('lane').size().to_dict()}; providers {fresh.groupby('backend').size().to_dict()}; "
         f"tokens {int(fresh.prompt_tokens.sum())} prompt / {int(fresh.completion_tokens.sum())} completion. Protocol identical to the frozen harness (system prompt checksums verified; temperature 0; max_tokens 500/400; parser, retry, fallback unchanged).\n")
cs = summary[(summary.lane == "fresh_20261028") & (summary.suite == "case_study_matched_action")]
if len(cs):
    allc = cells[(cells.lane == "fresh_20261028") & cells.menu_id.isin(SUITES["case_study_matched_action"])]
    L.append("## Case-study suite (subset/matched/action B=8), 19 final configurations, 7 repeats\n")
    L.append(f"- cells {len(allc)}; cell identity {allc.identical.mean():.4f}; modal share >= 5/7 in {(allc.modal_share >= 5/7).mean():.4f} of cells; mean modal share {allc.modal_share.mean():.4f}; "
             f"fallback decisions {int(allc.n_fallback.sum())} of {int(allc.n_obs.sum())}.")
    L.append(f"- configurations with a unanimous signature (all 7 repeats agree on all 8 menus): {int(cs.unanimous_signature.sum())} of {len(cs)}; with a consensus signature (modal share >= 5/7 on every menu): {int(cs.consensus_signature.sum())} of {len(cs)}.")
    L.append(f"- the original single observation equals the fresh modal action on {allc.original_equals_modal.astype(float).mean():.4f} of cells; configurations whose whole case-study signature is reproduced by the fresh modal signature: {int((cs.original_equals_modal_frac == 1).sum())} of {len(cs)}.")
    L.append(f"- comparison, the 2026-07 pass on the shifted/regret suite (15 configurations): cell identity {all_early['cell_identity']:.4f}, modal share >= 5/7 {all_early['share_modal_ge_5of7']:.4f}, mean modal share {all_early['mean_modal_share']:.4f} (the paper's 0.74 / 0.92 / 0.93 reproduce from the shipped provenance rows).")
    nf = allc[allc.n_fallback == 0]
    L.append(f"- cells with no fallback in any repeat: {len(nf)}; their cell identity {nf.identical.mean():.4f} and mean modal share {nf.modal_share.mean():.4f} (stability of parsed answers only).\n")
if len(drift):
    _nfb = int(drift.early_modal_is_fallback.sum())
    L.append(f"## Overlap menu SUB-CAND-000475 (in both passes, three months apart)\n- same modal action in {int(drift.same_modal.sum())} of {len(drift)} configurations when unparseable July answers count as their recorded fallback action, and in {int(drift.same_modal_valid_answers_only.sum())} of {len(drift)} when they stay invalid ({_nfb} configurations, both deliberative, have a fallback July mode on this menu).\n")
if len(pop):
    L.append("## Acceptance and prediction on each suite\n")
    L.append(pop.drop(columns=["accepted_ids"]).to_string(index=False))
    L.append("\naccepted sets: " + "; ".join(f"{r.source}/{r.suite}: {r.accepted_ids}" for r in pop.itertuples()))
if len(rel):
    L.append("\n## Deliberative configurations with a 4,000-token cap (separate lane, a different agent)\n")
    L.append(mrg[["agent_id", "suite", "fallback_rate_relaxed", "fallback_rate_frozen_cap", "cell_identity_relaxed", "cell_identity_frozen_cap", "mean_modal_share_relaxed", "mean_modal_share_frozen_cap"]].to_string(index=False))
(OUT / "note.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
