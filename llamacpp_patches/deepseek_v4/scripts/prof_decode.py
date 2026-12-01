#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
"""Per-token decode breakdown against a running llama-server. Usage: prof_decode.py PORT PID OUT.json [n_predict]
Streams one greedy answer; from the 4th token to the end it samples md0 sectors read, pgmajfault, nvidia-smi (util, PCIe rx), and runs perf."""
import json, os, subprocess, sys, time, urllib.request
PORT, PID, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 96
B = f"http://127.0.0.1:{PORT}"
def md0(): return int(open("/sys/block/md0/stat").read().split()[2]) * 512
def vm(k): return int([l.split()[1] for l in open("/proc/vmstat") if l.startswith(k + " ")][0])
def cpu_s(): f = open(f"/proc/{PID}/stat").read().split(")")[1].split(); return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
while True:
    try:
        urllib.request.urlopen(B + "/health", timeout=5); break
    except Exception: time.sleep(3)
post = lambda body, path="/completion": urllib.request.urlopen(urllib.request.Request(B + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=7200)
post({"prompt": "Hello", "n_predict": 8, "temperature": 0}).read()
msg = "Explain in detail how a modern CPU executes instructions out of order, covering the reorder buffer, register renaming and branch prediction."
r = post({"messages": [{"role": "user", "content": msg}], "max_tokens": NP, "temperature": 0, "stream": True, "cache_prompt": False}, "/v1/chat/completions")
times = []; text = ""; mark = None; dmon = perf = None
for line in r:
    line = line.decode().strip()
    if not line.startswith("data:"): continue
    if line[5:].strip() == "[DONE]": break
    d = json.loads(line[5:]); ch = (d.get("choices") or [{}])[0]; dl = ch.get("delta", {})
    piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
    if not piece and not ch.get("finish_reason"): continue
    times.append(time.time()); text += piece
    if len(times) == 4:
        mark = dict(t=time.time(), md0=md0(), majflt=vm("pgmajfault"), pgpgin=vm("pgpgin"), cpu=cpu_s(), n=len(times))
        dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "ut", "-d", "1"], stdout=open(OUT + ".dmon", "w"))
        perf = subprocess.Popen(["sudo", "-n", "perf", "record", "-F", "199", "-g", "-p", str(PID), "-o", OUT + ".perf", "--", "sleep", "40"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if ch.get("finish_reason"): break
end = dict(t=time.time(), md0=md0(), majflt=vm("pgmajfault"), pgpgin=vm("pgpgin"), cpu=cpu_s(), n=len(times))
dmon.terminate(); perf.wait()
n = end["n"] - mark["n"]; dt = end["t"] - mark["t"]
res = dict(tokens=n, s=dt, tok_s=n / dt, ms_per_tok=1000 * dt / n, md0_GB_per_tok=(end["md0"] - mark["md0"]) / n / 1e9,
           md0_GBps=(end["md0"] - mark["md0"]) / dt / 1e9, majflt_per_tok=(end["majflt"] - mark["majflt"]) / n,
           cpu_cores_busy=(end["cpu"] - mark["cpu"]) / dt, text=text[:300])
rows = [l.split() for l in open(OUT + ".dmon") if l.strip() and not l.startswith("#")]
if rows:
    for g in ("0", "1"):
        rr = [x for x in rows if x[0] == g]
        if rr: res[f"gpu{g}_sm_pct"] = sum(float(x[1]) for x in rr) / len(rr); res[f"gpu{g}_pcie_rx_MBps"] = sum(float(x[-1]) for x in rr) / len(rr)
json.dump(res, open(OUT, "w"), indent=1); print("PROF", json.dumps(res))
