"""
Fresh repeat pass for the RuleReveal LLM population (AAAI-27 #27714, N3 follow-up).

Protocol is byte-for-byte the frozen harness (agent_runner/scripts/llm_harness.py in
the submitted package): same system prompt (registry template text, checksum verified),
same menu rendering, temperature 0, max_tokens 500 (OpenAI, xAI) / 400 (Anthropic),
strict ANSWER-line parse, repair rule, one format-reminder retry, cheapest-feasible
fallback. Only the cache key gains a repetition index and a lane tag.

Keys are read from environment variables only and are never written anywhere.

Tiers (menus are candidate-bank menus of seed_2099_cfg_8f11d6007bac):
  1  case-study suite, subset/matched_deployment/action/graded B=8 (8 menus), 19 final configs
  2  the other two official B=8 subset suites (9 further menus), 19 final configs, plus the
     earlier repeat-pass suite (subset/shifted/regret, 8 menus) for the 4 Anthropic finals
     that never had a repeat pass
  3  completion of the 11 Anthropic configurations that passed screening but never reached
     the 1,000-cell bar (candidate 500 + matched 250 + shifted 250), one observation each
  relaxed  a separate lane for the step_by_step (deliberative) configurations with
     max_tokens 4000, tiers 1 and 2 menus, 7 repeats; a different decoding setting, so a
     different agent, reported separately

Usage:
  python3 llm_repeat_runner.py --tier 1 --repeats 7 --backend-set live --check-models
  python3 llm_repeat_runner.py --tier 1 --backend-set mock      (offline test)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

def _working_root():
    """The folder that holds data/, llmzip/ and results/ (post_review/README.md, "Working root").

    Taken from the environment variable RULEREVEAL_ROOT; otherwise from the first command-line
    argument when that is such a folder (the analysis scripts that import this module are run as
    `script.py <root>`); otherwise the current directory.
    """
    env = os.environ.get("RULEREVEAL_ROOT")
    if env:
        return Path(env)
    if len(sys.argv) > 1 and (Path(sys.argv[1]) / "llmzip").is_dir():
        return Path(sys.argv[1])
    return Path(".")


SCRATCH = _working_root()
RUN_ID = "seed_2099_cfg_8f11d6007bac"
BANK = SCRATCH / "data" / RUN_ID / RUN_ID
REGISTRY = SCRATCH / "llmzip" / "04_llm_collection" / "model_prompt_registry.csv"
PARSED = SCRATCH / "llmzip" / "04_llm_collection" / "parsed_actions_LONG.csv"
OUT = SCRATCH / "results" / "n3_fresh"

PERSONA_BY_TYPE = {"cost": "cost_min", "step_by_step": "deliberative", "reward": "reward_max",
                   "risk": "risk_averse", "satisficing": "satisficer", "terse": "terse"}
BACKEND_BY_PROVIDER = {"OpenAI": "openai", "Anthropic": "anthropic", "xAI": "grok"}
KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "grok": "XAI_API_KEY"}

SUITES = {
    "case_study_matched_action": ["SUB-CAND-000308", "SUB-CAND-000275", "SUB-CAND-000151", "SUB-CAND-000475",
                                  "SUB-CAND-000071", "SUB-CAND-000093", "SUB-CAND-000331", "SUB-CAND-000107"],
    "shifted_action": ["SUB-CAND-000275", "SUB-CAND-000308", "SUB-CAND-000331", "SUB-CAND-000357",
                       "SUB-CAND-000283", "SUB-CAND-000336", "SUB-CAND-000180", "SUB-CAND-000252"],
    "unweighted_b8": ["SUB-CAND-000275", "SUB-CAND-000308", "SUB-CAND-000475", "SUB-CAND-000151",
                      "SUB-CAND-000102", "SUB-CAND-000370", "SUB-CAND-000183", "SUB-CAND-000322"],
    "earlier_pass_shifted_regret": ["SUB-CAND-000336", "SUB-CAND-000283", "SUB-CAND-000452", "SUB-CAND-000475",
                                    "SUB-CAND-000017", "SUB-CAND-000326", "SUB-CAND-000471", "SUB-CAND-000143"],
}

FORMAT_REMINDER = (
    "Your previous reply could not be parsed. Reply again, ending with one "
    "line of exactly the form ANSWER: [I01, I03] or ANSWER: [] and nothing "
    "after it."
)
ANSWER_RE = re.compile(r"ANSWER:\s*\[([^\]]*)\]\s*$", re.MULTILINE)


# ------------------------------------------------------------------ frozen protocol (verbatim semantics)
def render(menu_row, items_df):
    it = items_df[items_df.menu_id == menu_row.menu_id].sort_values("item_index")
    lines = [f"Menu {menu_row.menu_id}",
             f"Capacity (max total cost): {menu_row.capacity}",
             f"Maximum items selectable: {menu_row.max_selected}",
             "", "id | reward | cost | risk | category"]
    for r in it.itertuples():
        lines.append(f"{r.item_id} | {r.reward} | {r.cost} | {r.risk} | {r.category}")
    lines += ["", "Which items do you select?"]
    return "\n".join(lines), it


def parse_and_repair(text, it):
    flags = []
    m = list(ANSWER_RE.finditer(text or ""))
    if not m:
        return None, ["unparseable"]
    raw = [t.strip() for t in m[-1].group(1).split(",") if t.strip()]
    valid = dict(zip(it.item_id, zip(it.cost, it.risk)))
    ids = []
    for t in raw:
        if t in valid and t not in ids:
            ids.append(t)
        else:
            flags.append(f"dropped:{t}")
    cap = it.attrs["capacity"]
    kmax = it.attrs["max_selected"]
    if len(ids) > kmax:
        ids = ids[:kmax]
        flags.append("truncated")
    cost = {r.item_id: r.cost for r in it.itertuples()}
    while ids and sum(cost[i] for i in ids) > cap + 1e-9:
        worst = max(ids, key=lambda i: cost[i])
        ids.remove(worst)
        flags.append(f"cap_drop:{worst}")
    return ("subset:EMPTY" if not ids else "subset:" + "|".join(sorted(ids))), flags


def fallback_action(it):
    feas = it[it.cost <= it.attrs["capacity"] + 1e-9]
    if len(feas) == 0:
        return "subset:EMPTY"
    return "subset:" + feas.sort_values(["cost", "item_id"]).item_id.iloc[0]


# ------------------------------------------------------------------ transports
def _post(req, tag):
    for attempt in range(7):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            if e.code in (408, 409, 425, 429, 500, 502, 503, 504, 529) and attempt < 6:
                time.sleep(min(60, (2 ** attempt) + random.random()))
                continue
            raise RuntimeError(f"{tag}: HTTP {e.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionResetError):
            if attempt < 6:
                time.sleep(min(60, (2 ** attempt) + random.random()))
                continue
            raise


def _usage(out):
    u = out.get("usage") or {}
    return {"prompt_tokens": u.get("prompt_tokens", u.get("input_tokens", "")),
            "completion_tokens": u.get("completion_tokens", u.get("output_tokens", "")),
            "provider_call_id": out.get("id", "")}


def call_openai_compatible(url, model, system, user, key, max_tokens):
    req = urllib.request.Request(
        url,
        data=json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}]}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    out = _post(req, model)
    text = out["choices"][0]["message"]["content"] or ""
    meta = _usage(out)
    meta.update({"latency_seconds": round(time.time() - t0, 3), "returned_model_id": out.get("model", model),
                 "finish_reason": out["choices"][0].get("finish_reason", "")})
    return text, meta


def call_anthropic(model, system, user, key, max_tokens):
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 0,
                         "system": system,
                         "messages": [{"role": "user", "content": user}]}).encode(),
        headers={"Content-Type": "application/json", "x-api-key": key,
                 "anthropic-version": "2023-06-01"})
    t0 = time.time()
    out = _post(req, model)
    text = "".join(b.get("text", "") for b in out["content"])
    meta = _usage(out)
    meta.update({"latency_seconds": round(time.time() - t0, 3), "returned_model_id": out.get("model", model),
                 "finish_reason": out.get("stop_reason", "")})
    return text, meta


class MockBackend:
    def __init__(self, persona):
        w = {"reward_max": (1, 0, 0), "risk_averse": (0.3, 0, -8), "cost_min": (0, -1, 0),
             "deliberative": (1, -0.5, -4), "terse": (1, -0.3, -2), "satisficer": (1, 0, -1)}[persona]
        self.w = w

    def __call__(self, model, system, user, key, max_tokens):
        rows = [l.split(" | ") for l in user.splitlines() if " | " in l][1:]
        it = pd.DataFrame(rows, columns=["item_id", "reward", "cost", "risk", "category"])
        for c in ("reward", "cost", "risk"):
            it[c] = it[c].astype(float)
        h = int(hashlib.sha1(user.encode()).hexdigest(), 16)
        s = self.w[0] * it.reward - self.w[1] * it.cost + self.w[2] * it.risk
        pick = it.item_id[np.argsort(-s.values)[:3]].tolist()
        meta = {"prompt_tokens": 300, "completion_tokens": 20, "provider_call_id": "mock",
                "latency_seconds": 0.0, "returned_model_id": "mock", "finish_reason": "stop"}
        if h % 17 == 0:
            return "I think the best items are " + ", ".join(pick), meta
        if h % 13 == 0:
            pick = pick + ["I99"]
        return "Considering the tradeoffs.\nANSWER: [" + ", ".join(pick) + "]", meta


def make_caller(backend, persona, mock):
    if mock:
        return MockBackend(persona)
    if backend == "openai":
        return lambda m, s, u, k, mt: call_openai_compatible("https://api.openai.com/v1/chat/completions", m, s, u, k, mt)
    if backend == "grok":
        return lambda m, s, u, k, mt: call_openai_compatible("https://api.x.ai/v1/chat/completions", m, s, u, k, mt)
    if backend == "anthropic":
        return call_anthropic
    raise ValueError(backend)


def list_models(backend, key):
    try:
        if backend == "openai":
            req = urllib.request.Request("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {key}"})
        elif backend == "grok":
            req = urllib.request.Request("https://api.x.ai/v1/models", headers={"Authorization": f"Bearer {key}"})
        else:
            req = urllib.request.Request("https://api.anthropic.com/v1/models?limit=1000",
                                         headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        out = _post(req, backend + "-models")
        return sorted(d.get("id") for d in out.get("data", []))
    except Exception as e:  # noqa: BLE001
        return [f"ERROR: {str(e)[:200]}"]


# ------------------------------------------------------------------ work plan
def load_bank():
    menus = pd.read_csv(BANK / "candidate" / "subset" / "menus.csv")
    items = pd.read_csv(BANK / "candidate" / "subset" / "items.csv")
    dm = pd.read_csv(BANK / "matched_deployment" / "subset" / "menus.csv")
    ds = pd.read_csv(BANK / "shifted_deployment" / "subset" / "menus.csv")
    di = {"matched": pd.read_csv(BANK / "matched_deployment" / "subset" / "items.csv"),
          "shifted": pd.read_csv(BANK / "shifted_deployment" / "subset" / "items.csv")}
    return {"candidate": (menus, items), "matched": (dm, di["matched"]), "shifted": (ds, di["shifted"])}


def registry():
    r = pd.read_csv(REGISTRY)
    r["persona"] = r.prompt_type.map(PERSONA_BY_TYPE)
    r["backend"] = r.provider.map(BACKEND_BY_PROVIDER)
    for _, row in r.iterrows():
        assert hashlib.sha256(row.prompt_template_text.encode()).hexdigest() == row.prompt_template_checksum, row.agent_id
    return r


def deployment_sample():
    """The 250 matched + 250 shifted deployment menus of the original collection, recovered
    from the completed configurations' rows (every final configuration observed the same 500)."""
    p = pd.read_csv(PARSED, usecols=["agent_id", "bank", "menu_id"])
    fin = registry()
    fin = fin[fin.status == "final"].agent_id
    q = p[p.agent_id.isin(fin) & p.bank.isin(["matched", "shifted"])]
    out = {}
    for b in ("matched", "shifted"):
        sets = [set(g.menu_id) for _, g in q[q.bank == b].groupby("agent_id")]
        common = set.intersection(*sets)
        assert len(common) == 250, (b, len(common))
        out[b] = sorted(common)
    return out


def plan(tier, repeats, reg):
    """Returns a list of (agent_row, bank, menu_id, repetition, lane, max_tokens_override)."""
    final = reg[reg.status == "final"]
    jobs = []
    if tier == "1":
        for _, a in final.iterrows():
            for mid in SUITES["case_study_matched_action"]:
                for rep in range(repeats):
                    jobs.append((a, "candidate", mid, rep, "fresh_20261028", None))
    elif tier == "2":
        extra = [m for s in ("shifted_action", "unweighted_b8") for m in SUITES[s]]
        extra = [m for m in dict.fromkeys(extra) if m not in SUITES["case_study_matched_action"]]
        for _, a in final.iterrows():
            for mid in extra:
                for rep in range(repeats):
                    jobs.append((a, "candidate", mid, rep, "fresh_20261028", None))
        anth = final[final.backend == "anthropic"]
        for _, a in anth.iterrows():
            for mid in SUITES["earlier_pass_shifted_regret"]:
                if mid in SUITES["case_study_matched_action"]:
                    continue
                for rep in range(repeats):
                    jobs.append((a, "candidate", mid, rep, "fresh_20261028", None))
    elif tier == "3":
        att = pd.read_csv(SCRATCH / "results" / "n3" / "llm_attrition.csv")
        inc = set(att[att.stage == "passed_screening_incomplete"].agent_id)
        bank = load_bank()
        dep = deployment_sample()
        for _, a in reg[reg.agent_id.isin(inc)].iterrows():
            for mid in bank["candidate"][0].menu_id:
                jobs.append((a, "candidate", mid, 0, "completion_20261028", None))
            for b in ("matched", "shifted"):
                for mid in dep[b]:
                    jobs.append((a, b, mid, 0, "completion_20261028", None))
    elif tier == "relaxed":
        delib = reg[(reg.prompt_type == "step_by_step")]
        delib = delib[delib.status.eq("final") | delib.agent_id.isin(
            set(pd.read_csv(SCRATCH / "results" / "n3" / "llm_attrition.csv").query("stage=='passed_screening_incomplete'").agent_id))]
        menus = list(dict.fromkeys(SUITES["case_study_matched_action"] + SUITES["shifted_action"] + SUITES["unweighted_b8"]))
        for _, a in delib.iterrows():
            for mid in menus:
                for rep in range(repeats):
                    jobs.append((a, "candidate", mid, rep, "relaxed_tokens_4000", 4000))
    elif tier == "relaxed_deploy":
        att = pd.read_csv(SCRATCH / "results" / "n3" / "llm_attrition.csv")
        delib = reg[(reg.prompt_type == "step_by_step")]
        delib = delib[delib.status.eq("final") | delib.agent_id.isin(set(att.query("stage=='passed_screening_incomplete'").agent_id))]
        dep = deployment_sample()
        for _, a in delib.iterrows():
            for b in ("matched", "shifted"):
                for mid in dep[b]:
                    jobs.append((a, b, mid, 0, "relaxed_tokens_4000", 4000))
    else:
        raise ValueError(tier)
    return jobs


# ------------------------------------------------------------------ execution
LOCK = threading.Lock()


def run_job(job, bank, caller, key, cache_f, mock):
    a, bk, mid, rep, lane, mt_override = job
    menus, items = bank[bk]
    mrow = menus[menus.menu_id == mid].iloc[0]
    prompt, it = render(mrow, items)
    it.attrs["capacity"] = float(mrow.capacity)
    it.attrs["max_selected"] = int(mrow.max_selected)
    system = a.prompt_template_text
    max_tokens = mt_override or (400 if a.backend == "anthropic" else 500)
    transcript = []
    text, meta = caller(a.requested_model_id, system, prompt, key, max_tokens)
    transcript.append({"attempt": 1, "raw_response_text": text, **meta})
    act, flags = parse_and_repair(text, it)
    attempt = 1
    if act is None:
        text, meta = caller(a.requested_model_id, system, prompt + "\n\n" + FORMAT_REMINDER, key, max_tokens)
        transcript.append({"attempt": 2, "raw_response_text": text, **meta})
        attempt = 2
        act, flags = parse_and_repair(text, it)
        if act is None:
            act, flags = fallback_action(it), ["fallback"]
    outcome = ("fallback_invalid" if "fallback" in flags else
               "repaired" if any(x.startswith(("truncated", "cap_drop", "dropped")) for x in flags) else "parsed")
    rec = dict(agent_id=a.agent_id, run_id=RUN_ID, domain="subset", backend=a.backend,
               model_pinned=a.requested_model_id, returned_model_id=meta.get("returned_model_id", ""),
               persona=a.persona, bank=bk, menu_id=mid, repetition=rep, attempt_number=attempt,
               action=act, flags="|".join(flags), raw_response_text=text,
               prompt_tokens=meta.get("prompt_tokens", ""), completion_tokens=meta.get("completion_tokens", ""),
               latency_seconds=meta.get("latency_seconds", ""), provider_call_id=meta.get("provider_call_id", ""),
               finish_reason=meta.get("finish_reason", ""),
               decoding_settings=f"temperature=0;max_tokens={max_tokens}", lane=lane,
               outcome_status=outcome, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
               system_sha256=hashlib.sha256(system.encode()).hexdigest(),
               ts=time.time(), transcript=json.dumps(transcript),
               cache_key=hashlib.sha256(f"{lane}|{a.requested_model_id}|{a.persona}|{bk}|{mid}|{rep}|{max_tokens}|{prompt}".encode()).hexdigest()[:24],
               mock=bool(mock))
    with LOCK:
        cache_f.write(json.dumps(rec) + "\n")
        cache_f.flush()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=["1", "2", "3", "relaxed", "relaxed_deploy"])
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--backend-set", default="live", choices=["live", "mock"])
    ap.add_argument("--workers", type=int, default=4, help="threads per provider")
    ap.add_argument("--check-models", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="list models for every planned backend and exit")
    ap.add_argument("--only-backend", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    mock = a.backend_set == "mock"
    OUT.mkdir(parents=True, exist_ok=True)
    reg = registry()
    bank = load_bank()
    jobs = plan(a.tier, a.repeats, reg)
    if a.only_backend:
        jobs = [j for j in jobs if j[0].backend == a.only_backend]
    if a.limit:
        jobs = jobs[: a.limit]
    cache_path = OUT / f"cache_tier{a.tier}{'_mock' if mock else ''}.jsonl"
    seen = set()
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            try:
                seen.add(json.loads(line)["cache_key"])
            except Exception:
                pass
    # cache keys of planned jobs
    def key_of(job):
        aa, bk, mid, rep, lane, mt = job
        menus, items = bank[bk]
        prompt, _ = render(menus[menus.menu_id == mid].iloc[0], items)
        max_tokens = mt or (400 if aa.backend == "anthropic" else 500)
        return hashlib.sha256(f"{lane}|{aa.requested_model_id}|{aa.persona}|{bk}|{mid}|{rep}|{max_tokens}|{prompt}".encode()).hexdigest()[:24]
    todo = [j for j in jobs if key_of(j) not in seen]
    print(f"tier {a.tier}: {len(jobs)} planned decisions, {len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    keys = {}
    if a.check_only:
        report = {}
        for b in sorted(set(j[0].backend for j in jobs)):
            k = os.environ.get(KEY_ENV[b])
            if not k:
                report[b] = {"error": f"missing {KEY_ENV[b]}"}
                continue
            ids = list_models(b, k)
            wanted = sorted(set(j[0].requested_model_id for j in jobs if j[0].backend == b))
            report[b] = {"wanted": wanted, "present": [w for w in wanted if w in ids], "missing": [w for w in wanted if w not in ids],
                         "n_listed": len(ids), "listing_error": ids[0] if ids and str(ids[0]).startswith("ERROR") else ""}
        (OUT / f"model_check_tier{a.tier}.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1), flush=True)
        return
    if not mock:
        for b in sorted(set(j[0].backend for j in todo)):
            k = os.environ.get(KEY_ENV[b])
            if not k:
                raise SystemExit(f"missing {KEY_ENV[b]} for backend {b}; refusing to run")
            keys[b] = k
        if a.check_models:
            report = {}
            for b, k in keys.items():
                ids = list_models(b, k)
                wanted = sorted(set(j[0].requested_model_id for j in todo if j[0].backend == b))
                report[b] = {"wanted": wanted, "present": [w for w in wanted if w in ids],
                             "missing": [w for w in wanted if w not in ids], "n_listed": len(ids),
                             "listing_error": ids[0] if ids and str(ids[0]).startswith("ERROR") else ""}
            (OUT / f"model_check_tier{a.tier}.json").write_text(json.dumps(report, indent=1))
            print(json.dumps(report, indent=1), flush=True)
    stats = {"done": 0, "fallback": 0, "repaired": 0, "retried": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}
    errors = []
    t0 = time.time()
    with open(cache_path, "a") as cache_f:
        by_backend = {}
        for j in todo:
            by_backend.setdefault(j[0].backend, []).append(j)
        futures = []
        pools = []
        for b, js in by_backend.items():
            ex = ThreadPoolExecutor(max_workers=a.workers)
            pools.append(ex)
            for j in js:
                caller = make_caller(b, j[0].persona, mock)
                futures.append(ex.submit(run_job, j, bank, caller, keys.get(b), cache_f, mock))
        for i, f in enumerate(as_completed(futures), 1):
            try:
                rec = f.result()
                stats["done"] += 1
                stats["fallback"] += rec["outcome_status"] == "fallback_invalid"
                stats["repaired"] += rec["outcome_status"] == "repaired"
                stats["retried"] += rec["attempt_number"] == 2
                for k in ("prompt_tokens", "completion_tokens"):
                    try:
                        stats[k] += int(rec[k] or 0)
                    except (TypeError, ValueError):
                        pass
            except Exception as e:  # noqa: BLE001
                stats["errors"] += 1
                errors.append(str(e)[:300])
            if i % 50 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} done, {stats}, {time.time() - t0:.0f}s", flush=True)
        for ex in pools:
            ex.shutdown(wait=True)
    (OUT / f"run_stats_tier{a.tier}{'_mock' if mock else ''}.json").write_text(
        json.dumps({"stats": stats, "errors": errors[:50], "n_errors": len(errors),
                    "elapsed_seconds": round(time.time() - t0, 1), "planned": len(jobs), "ran": len(todo)}, indent=1))
    print("final", json.dumps(stats), f"errors={len(errors)}", flush=True)
    if errors:
        print("first errors:", *errors[:5], sep="\n  ")


if __name__ == "__main__":
    main()
