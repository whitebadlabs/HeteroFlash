d = "/data/heteroflash/repo/bench/dualrt/"
s = open(d + "late_agg.py").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
rep('"""2026-11-25 late weak picks: per-point and per-boot summaries.', '"""2026-11-26 late lane: late_agg.py + lane fields (lane_conn_on_req_us: requests served on the second lane, their server wall us\nincluding queueing behind main-lane work on the v6 server). Original: 2026-11-25 late weak picks: per-point and per-boot summaries.')
rep('''           "late_layer_windows": lp[0], "late_compiled": b.get("late_compiled")}''', '''           "late_layer_windows": lp[0], "late_compiled": b.get("late_compiled")}
    la, lb = a.get("lane_conn_on_req_us") or [0] * 4, b.get("lane_conn_on_req_us") or [0] * 4
    out.update({"lane_on": lb[1], "lane_req_win": round((lb[2] - la[2]) / nwin, 1), "lane_server_ms": round((lb[3] - la[3]) / max(lb[2] - la[2], 1) / 1e3, 3),
                "lane_live": lb[2] - la[2] > 0})''')
rep('''"late_experts_per_latewin", "main_rt_ms", "tok_s_f200")}''', '''"late_experts_per_latewin", "main_rt_ms", "tok_s_f200", "lane_req_win", "late_rt_ms")}''')
rep('''late req/win | late experts/late win | server ms/win |")''', '''late req/win | late experts/late win | server ms/win | lane req/win | main rt ms | late rt ms |")''')
rep('''print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")''', '''print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")''')
rep('''f"{r['med_late_req_win']:.1f} | {r['med_late_experts_per_latewin']:.2f} | {r['med_server_ms_per_win']:.1f} |")''', '''f"{r['med_late_req_win']:.1f} | {r['med_late_experts_per_latewin']:.2f} | {r['med_server_ms_per_win']:.1f} | {r['med_lane_req_win']:.1f} | {r['med_main_rt_ms']:.3f} | {r['med_late_rt_ms']:.3f} |")''')
open(d + "lane_agg.py", "w").write(s)
print("ok")
