#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate phase 1 task anchoring client (stdlib). Greedy (temperature 0), max-num-seqs 1 server, items in file order.
  gate_tasks.py run TASK OUT.jsonl [URL]   -> one line per item: id, ok (bool, except humaneval: scored by 'exec'), text, tokens, s
  gate_tasks.py exec IN.jsonl OUT.jsonl    -> humaneval: run prompt+completion+test+check(entry) per item (call inside a --network none container)
Chat-style tasks use /v1/completions with the server template rendered by hand and an empty thinking block (same for every point):
  "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{msg}<|assistant|><think></think>"; humaneval is a raw code completion."""
import json, os, re, subprocess, sys, time, urllib.request
T = "/data/heteroflash/repo/data/gate/tasks"
def post(url, body, timeout=3600):
    r = urllib.request.Request(url + "/v1/completions", data=json.dumps(dict(body, model="GLM-5.3-Flash", temperature=0)).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); o = json.load(urllib.request.urlopen(r, timeout=timeout)); return o, time.perf_counter() - t0
def chat(msg): return f"[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{msg}<|assistant|><think></think>"
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def gsm_ok(text, ans):
    m = re.findall(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    v = (m[-1] if m else (NUM.findall(text) or [""])[-1]).replace(",", "").rstrip(".")
    try: return abs(float(v) - float(ans)) < 1e-6
    except ValueError: return False
def words(t): return re.findall(r"\b\w+\b", t)
def if_check(iid, kw, r):
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    def rel(n, N, key="relation"): return (n < N) if kw.get(key) == "less than" else (n >= N)
    if iid == "punctuation:no_comma": return "," not in r
    if iid == "change_case:english_lowercase": return r == r.lower() and any(c.isalpha() for c in r)
    if iid == "change_case:english_capital": return r == r.upper() and any(c.isalpha() for c in r)
    if iid == "change_case:capital_word_frequency": return rel(len([w for w in words(r) if w.isupper()]), kw["capital_frequency"], "capital_relation")
    if iid == "detectable_format:number_bullet_lists": return len(re.findall(r"^\s*[\*\-]\s", r, re.M)) == kw["num_bullets"]
    if iid == "length_constraints:number_words": return rel(len(words(r)), kw["num_words"])
    if iid == "length_constraints:number_paragraphs": return len([p for p in re.split(r"\s?\*\*\*\s?", r) if p.strip()]) == kw["num_paragraphs"]
    if iid == "keywords:existence": return all(re.search(k, r, re.I) for k in kw["keywords"])
    if iid == "keywords:forbidden_words": return not any(re.search(r"\b" + k + r"\b", r, re.I) for k in kw["forbidden_words"])
    if iid == "keywords:letter_frequency": return rel(r.lower().count(kw["letter"].lower()), kw["let_frequency"], "let_relation")
    if iid == "startend:end_checker": return r.strip().lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "startend:quotation": s = r.strip(); return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "detectable_format:title": return re.search(r"<<[^\n]+>>", r) is not None
    if iid == "detectable_content:postscript": return re.search(r"\s*" + re.escape(kw.get("postscript_marker", "P.S.")).lower(), r.lower()) is not None
    if iid == "detectable_format:number_highlighted_sections": return len(re.findall(r"\*[^\n\*]+\*", r)) >= kw["num_highlights"]
    raise KeyError(iid)
def run(task, out, url):
    items = [json.loads(l) for l in open(f"{T}/{task}.jsonl")]
    if task == "longkv" and not out.endswith("_ref_longkv.jsonl"):   # 2026-11-29: prefill ~95 tok/s -> 98 min for 30 items; other points: ids 0-9 (8K) + 15-19 (16K)
        items = [it for it in items if it["id"] < 10 or 15 <= it["id"] < 20]
    done = set()
    if os.path.exists(out):
        for l in open(out):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    f = open(out, "a")
    for it in items:
        if it["id"] in done: continue
        if task == "gsm8k":
            o, dt = post(url, {"prompt": chat(it["question"] + "\nSolve it step by step and end with the line 'The answer is N.' where N is a number."), "max_tokens": 512})
            t = o["choices"][0]["text"]; ok = gsm_ok(t, it["answer"])
        elif task == "humaneval":
            o, dt = post(url, {"prompt": it["prompt"], "max_tokens": 384, "stop": ["\ndef ", "\nclass ", "\nif __name__", "\nprint("]})
            t = o["choices"][0]["text"]; ok = None
        elif task == "ifeval":
            o, dt = post(url, {"prompt": chat(it["prompt"]), "max_tokens": 768})
            t = o["choices"][0]["text"]; per = [bool(if_check(i, k, t)) for i, k in zip(it["ids"], it["kwargs"])]; ok = all(per)
        elif task == "longkv":
            o, dt = post(url, {"prompt": chat(it["prompt"]), "max_tokens": 16})
            t = o["choices"][0]["text"]; ok = it["answer"] in t
        rec = {"id": it["id"], "ok": ok, "text": t, "tokens": o["usage"]["completion_tokens"], "prompt_tokens": o["usage"]["prompt_tokens"],
               "finish": o["choices"][0].get("finish_reason"), "s": round(dt, 2)}
        if task == "ifeval": rec["per"] = per
        f.write(json.dumps(rec) + "\n"); f.flush()
def exe(inp, out):
    items = {it["id"]: it for it in (json.loads(l) for l in open(f"{T}/humaneval.jsonl"))}
    res = []
    for l in open(inp):
        r = json.loads(l); it = items[r["id"]]
        prog = it["prompt"] + r["text"] + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
        try: ok = subprocess.run([sys.executable, "-I", "-c", prog], capture_output=True, timeout=20).returncode == 0
        except subprocess.TimeoutExpired: ok = False
        r["ok"] = ok; res.append(r)
    open(out, "w").write("".join(json.dumps(r) + "\n" for r in res)); print(json.dumps({"n": len(res), "pass": sum(r["ok"] for r in res)}))
if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8095")
    else: exe(sys.argv[2], sys.argv[3])
