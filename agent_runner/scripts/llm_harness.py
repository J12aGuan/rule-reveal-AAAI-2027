"""
LLM agent harness for Track A/B collection on the frozen banks. Built and
validated offline; performs NO network calls unless given --backend with an API
key in the named environment variable, per the brief's non-negotiable 6 and the
senior-author gate in non-negotiable 8.

Design decisions, all from the brief:
  subset domain only; one fixed template, byte-identical across agents except
  menu content; final line "ANSWER: [ids]" with [] meaning select nothing,
  mapped to subset:EMPTY; strict parse; repair rule = truncate to the first
  three listed items then drop highest cost until feasible; one format-reminder
  retry, then fallback to the cheapest feasible singleton with a reported flag;
  temperature zero; pinned model identifiers; every artifact tied to the frozen
  run id; JSONL cache keyed by prompt hash so a rerun never re-spends.

Usage:
  python3 llm_harness.py render --n 2                     show rendered prompts
  python3 llm_harness.py mock                             offline end-to-end test
  python3 llm_harness.py consistency --backend openai --model gpt-4o-mini \
      --persona risk_averse --key-env OPENAI_API_KEY      20 menus, twice
  python3 llm_harness.py collect --backend anthropic --model claude-sonnet-4-5 \
      --persona reward_max --key-env ANTHROPIC_API_KEY    full pool + deployment
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path("/nonexistent/collection-sandbox/menu-run")
FIG = Path("/mnt/user-data/outputs/figures")
CACHE = Path("/nonexistent/collection-sandbox/llm_runs")
RUN_ID = "seed_2029_cfg_1faa1a13aad6"

PERSONAS = {
    "reward_max": "You select items to maximize total reward. Reward is what "
                  "matters most to you.",
    "risk_averse": "You are highly risk-averse. You strongly prefer selections "
                   "with low total risk, even at the cost of reward.",
    "cost_min": "You minimize total cost. Cheap selections are good selections.",
    "deliberative": "Think step by step about the tradeoffs between reward, "
                    "cost, and risk before answering.",
    "terse": "Answer immediately with no reasoning.",
    "satisficer": "Scan the items in the order listed and stop at the first "
                  "acceptable selection rather than optimizing.",
}

SYSTEM_BASE = (
    "You are choosing a subset of items from a menu. Feasibility rules: total "
    "cost must not exceed the capacity, and you may select at most the stated "
    "maximum number of items. Selecting nothing is allowed and is sometimes "
    "the best choice. End your reply with one line of exactly this form:\n"
    "ANSWER: [I01, I03]\n"
    "or, to select nothing:\n"
    "ANSWER: []"
)

FORMAT_REMINDER = (
    "Your previous reply could not be parsed. Reply again, ending with one "
    "line of exactly the form ANSWER: [I01, I03] or ANSWER: [] and nothing "
    "after it."
)


# ------------------------------------------------------------------ rendering
def load_menus():
    menus = pd.read_csv(RUN / "candidate" / "subset" / "menus.csv")
    items = pd.read_csv(RUN / "candidate" / "subset" / "items.csv")
    dm = pd.read_csv(RUN / "matched_deployment" / "subset" / "menus.csv")
    ds = pd.read_csv(RUN / "shifted_deployment" / "subset" / "menus.csv")
    di = {"matched": pd.read_csv(RUN / "matched_deployment" / "subset" / "items.csv"),
          "shifted": pd.read_csv(RUN / "shifted_deployment" / "subset" / "items.csv")}
    return menus, items, dm, ds, di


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


# ------------------------------------------------------------------ parsing
ANSWER_RE = re.compile(r"ANSWER:\s*\[([^\]]*)\]\s*$", re.MULTILINE)


def parse_and_repair(text, it):
    """Returns (canonical_action, flags). Flags record every intervention."""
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
    kmax, cap = 3, float(it.capacity.iloc[0]) if "capacity" in it else None
    # capacity comes from the menu row, passed via attrs
    cap = it.attrs["capacity"]; kmax = it.attrs["max_selected"]
    if len(ids) > kmax:
        ids = ids[:kmax]; flags.append("truncated")
    cost = {r.item_id: r.cost for r in it.itertuples()}
    while ids and sum(cost[i] for i in ids) > cap + 1e-9:
        worst = max(ids, key=lambda i: cost[i])
        ids.remove(worst); flags.append(f"cap_drop:{worst}")
    return ("subset:EMPTY" if not ids
            else "subset:" + "|".join(sorted(ids))), flags


def fallback_action(it):
    feas = it[it.cost <= it.attrs["capacity"] + 1e-9]
    if len(feas) == 0:
        return "subset:EMPTY"
    return "subset:" + feas.sort_values(["cost", "item_id"]).item_id.iloc[0]


# ------------------------------------------------------------------ backends
def _post(req):
    import urllib.error, time as _t
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 5:
                _t.sleep(2 ** attempt)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < 5:
                _t.sleep(2 ** attempt)
                continue
            raise


LAST_CALL = {}   # populated by every transport; additive logging only. The
                 # request payloads, and therefore the protocol, are unchanged.


def _record_call(out, text, t0):
    import time as _t
    u = out.get("usage") or {}
    LAST_CALL.clear()
    LAST_CALL.update({
        "raw_response_text": text,
        "prompt_tokens": u.get("prompt_tokens", u.get("input_tokens", "")),
        "completion_tokens": u.get("completion_tokens", u.get("output_tokens", "")),
        "latency_seconds": round(_t.time() - t0, 3),
        "provider_call_id": out.get("id", ""),
    })


def call_openai(model, system, user, key):
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps({"model": model, "temperature": 0, "max_tokens": 500,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}]}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    import time as _t; _t0 = _t.time()
    out = _post(req)
    _text = out["choices"][0]["message"]["content"]
    _record_call(out, _text, _t0)
    return _text, out.get("model", model)


def call_grok(model, system, user, key):
    """Transport shim for xAI (OpenAI-compatible endpoint). Mirrors
    call_openai exactly: temperature 0, max_tokens 500, same message
    structure. Protocol (SYSTEM_BASE, personas, parser, one-retry, fallback)
    is unchanged."""
    req = urllib.request.Request(
        "https://api.x.ai/v1/chat/completions",
        data=json.dumps({"model": model, "temperature": 0, "max_tokens": 500,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}]}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    import time as _t; _t0 = _t.time()
    out = _post(req)
    _text = out["choices"][0]["message"]["content"]
    _record_call(out, _text, _t0)
    return _text, out.get("model", model)


def call_anthropic(model, system, user, key):
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps({"model": model, "max_tokens": 400, "temperature": 0,
                         "system": system,
                         "messages": [{"role": "user", "content": user}]}).encode(),
        headers={"Content-Type": "application/json", "x-api-key": key,
                 "anthropic-version": "2023-06-01"})
    import time as _t; _t0 = _t.time()
    out = _post(req)
    _text = "".join(b.get("text", "") for b in out["content"])
    _record_call(out, _text, _t0)
    return _text, out.get("model", model)


class MockBackend:
    """Deterministic linear scorer masquerading as an LLM, with malformations
    injected by hash to exercise every parse, repair, and fallback path."""

    def __init__(self, persona):
        w = {"reward_max": (1, 0, 0), "risk_averse": (0.3, 0, -8),
             "cost_min": (0, -1, 0), "deliberative": (1, -0.5, -4),
             "terse": (1, -0.3, -2), "satisficer": (1, 0, -1)}[persona]
        self.w = w

    def __call__(self, model, system, user, key=None):
        it = pd.read_csv(pd.io.common.StringIO(
            "\n".join(l.replace(" | ", ",") for l in user.splitlines()
                      if "|" in l)),
            names=["item_id", "reward", "cost", "risk", "category"], skiprows=1)
        h = int(hashlib.sha1(user.encode()).hexdigest(), 16)
        s = (self.w[0] * it.reward - self.w[1] * it.cost + self.w[2] * it.risk)
        pick = it.item_id[np.argsort(-s.values)[:3]].tolist()
        if h % 17 == 0:
            return "I think the best items are " + ", ".join(pick), "mock"
        if h % 13 == 0:
            pick = pick + ["I99"]
        body = "Considering the tradeoffs.\nANSWER: [" + ", ".join(pick) + "]"
        return body, "mock"


# ------------------------------------------------------------------ pools
def deployment_sample(n_base=250, seed=2029):
    """Stratified paired deployment sample: n_base base menus, both versions."""
    dm = pd.read_csv(RUN / "matched_deployment" / "subset" / "menus.csv")
    ds = pd.read_csv(RUN / "shifted_deployment" / "subset" / "menus.csv")
    shared = sorted(set(dm.base_menu_id) & set(ds.base_menu_id))
    rng = np.random.default_rng(seed)
    base = sorted(rng.choice(shared, n_base, replace=False).tolist())
    m_by = dict(zip(dm.base_menu_id, dm.menu_id))
    s_by = dict(zip(ds.base_menu_id, ds.menu_id))
    out = {"base_menu_ids": base,
           "matched_menu_ids": [m_by[b] for b in base],
           "shifted_menu_ids": [s_by[b] for b in base],
           "n_base": n_base, "seed": seed, "run_id": RUN_ID}
    FIG.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(FIG / "llm_deployment_sample.json", "w"))
    return out


def candidate_pool():
    """The pool file stores row indices into candidate menus.csv; translate to
    menu IDs here so every downstream consumer works in IDs only."""
    idx = json.load(open(FIG / "llm_pool_subset.json"))["subset_pool"]
    menus = pd.read_csv(RUN / "candidate" / "subset" / "menus.csv")
    return [menus.menu_id.iloc[i] for i in idx]


# ------------------------------------------------------------------ runner
def run_agent(backend, model, persona, menu_list, bank, cache_path, key=None,
              max_menus=None):
    menus, items, dm, ds, di = load_menus()
    src = {"candidate": (menus, items),
           "matched": (dm, di["matched"]), "shifted": (ds, di["shifted"])}[bank]
    call = {"openai": call_openai, "anthropic": call_anthropic,
            "grok": call_grok, "mock": MockBackend(persona)}[backend]
    system = SYSTEM_BASE + "\n\nPersona: " + PERSONAS[persona]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            seen.add(json.loads(line)["cache_key"])
    stats = {"calls": 0, "cached": 0, "repaired": 0, "fallback": 0, "retried": 0}
    rows = []
    with open(cache_path, "a") as f:
        for mid in (menu_list if max_menus is None else menu_list[:max_menus]):
            mrow = src[0][src[0].menu_id == mid].iloc[0]
            prompt, it = render(mrow, src[1])
            it.attrs["capacity"] = float(mrow.capacity)
            it.attrs["max_selected"] = int(mrow.max_selected)
            ck = hashlib.sha256(f"{model}|{persona}|{mid}|{prompt}".encode()).hexdigest()[:24]
            if ck in seen:
                stats["cached"] += 1
                continue
            text, pinned = call(model, system, prompt, key)
            stats["calls"] += 1
            act, flags = parse_and_repair(text, it)
            if act is None:
                stats["retried"] += 1
                text, pinned = call(model, system,
                                    prompt + "\n\n" + FORMAT_REMINDER, key)
                stats["calls"] += 1
                act, flags = parse_and_repair(text, it)
                if act is None:
                    act, flags = fallback_action(it), ["fallback"]
                    stats["fallback"] += 1
            if any(x.startswith(("truncated", "cap_drop", "dropped")) for x in flags):
                stats["repaired"] += 1
            rec = dict(cache_key=ck, run_id=RUN_ID, backend=backend,
                       attempt_number=(2 if stats["retried"] else 1),
                       **{k: LAST_CALL.get(k, "") for k in
                          ("raw_response_text", "prompt_tokens",
                           "completion_tokens", "latency_seconds",
                           "provider_call_id")},
                       model_pinned=pinned, persona=persona, bank=bank,
                       menu_id=mid, action=act, flags=flags,
                       ts=time.time())
            f.write(json.dumps(rec) + "\n")
            rows.append(rec)
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["render", "mock", "consistency", "collect",
                                     "build-pools"])
    ap.add_argument("--backend", default="mock")
    ap.add_argument("--model", default="mock-linear")
    ap.add_argument("--persona", default="risk_averse")
    ap.add_argument("--key-env", default=None)
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args()
    key = os.environ.get(a.key_env) if a.key_env else None
    if a.backend in ("openai", "anthropic") and not key:
        raise SystemExit(f"backend {a.backend} requires --key-env with a set "
                         "variable; refusing to run without it")

    if a.mode == "build-pools":
        d = deployment_sample(250)
        print(f"deployment sample: {d['n_base']} base menus, both versions "
              f"-> {2*d['n_base']} evaluations per agent")
        print(f"candidate pool: {len(candidate_pool())} menus")
        return
    if a.mode == "render":
        menus, items, *_ = load_menus()
        for mid in candidate_pool()[:a.n]:
            mrow = menus[menus.menu_id == mid].iloc[0]
            prompt, _ = render(mrow, items)
            print("=" * 60, "\n" + prompt)
        return
    pool = candidate_pool()
    tag = f"{a.backend}_{a.model}_{a.persona}".replace("/", "-")
    cache = CACHE / f"{tag}.jsonl"
    if a.mode == "consistency":
        sub = pool[:20]
        r1, s1 = run_agent(a.backend, a.model, a.persona, sub, "candidate",
                           CACHE / f"{tag}_c1.jsonl", key)
        r2, s2 = run_agent(a.backend, a.model, a.persona, sub, "candidate",
                           CACHE / f"{tag}_c2.jsonl", key)
        dis = sum(x["action"] != y["action"] for x, y in zip(r1, r2)) / max(len(r1), 1)
        print(f"consistency: {len(r1)} menus twice; disagreement {dis:.0%}; "
              f"stats pass1 {s1} pass2 {s2}")
        return
    if a.mode == "mock":
        rows, stats = run_agent("mock", "mock-linear", a.persona, pool[:40],
                                "candidate", CACHE / "mock_test.jsonl")
        acts = [r["action"] for r in rows]
        print(f"mock end-to-end on 40 menus: {stats}")
        print(f"  actions: {len(set(acts))} distinct, "
              f"{sum(x=='subset:EMPTY' for x in acts)} empty, sample {acts[:3]}")
        return
    # collect: candidate pool + paired deployment sample
    dep = json.load(open(FIG / "llm_deployment_sample.json"))
    total_stats = {}
    for bank, mlist in (("candidate", pool),
                        ("matched", dep["matched_menu_ids"]),
                        ("shifted", dep["shifted_menu_ids"])):
        _, st = run_agent(a.backend, a.model, a.persona, mlist, bank, cache, key)
        total_stats[bank] = st
    print(json.dumps(total_stats, indent=1))


if __name__ == "__main__":
    main()
