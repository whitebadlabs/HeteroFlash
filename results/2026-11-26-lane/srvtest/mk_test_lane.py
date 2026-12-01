import sys
d = sys.argv[1]
s = open(d + "/test_late.py").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
rep('''"""Unit test (2026-11-25) of hook_late:''', '''"""Unit test (2026-11-26) of hook_lane = test_late.py (hook_late) + the second lane: two fake workstation servers (main port,
late-lane port); decode late requests go to the lane server (heartbeat bit cleared), prefill chunk 1 (layer | 0x100) stays on the
main lane, mb_set_lane(0) restores the single-lane order, CUDA-graph replays with the late flag and the lane switch flipped.
Original hook_late docstring: Unit test (2026-11-25) of hook_late:''')
rep("SEEN = []\n", "SEEN = []\nSEEN_L = []\n")
rep("def serve(srv):\n    c, _ = srv.accept()", "def serve(srv, seen=None):\n    seen = SEEN if seen is None else seen\n    c, _ = srv.accept()")
rep("        SEEN.append((lay, npairs))", "        seen.append((lay, npairs, flags))")
rep('os.path.join(os.path.dirname(os.path.abspath(__file__)), "hook_late", "hf_drt.cu")', 'os.path.join(os.path.dirname(os.path.abspath(__file__)), "hook_lane", "hf_drt.cu")')
rep('ext = load(name="hf_drt_late"', 'ext = load(name="hf_drt_lane"')
rep('''    threading.Thread(target=serve, args=(srv,), daemon=True).start()
    ext.mb_init(42 * 8, "127.0.0.1", srv.getsockname()[1], 3 | 4)''', '''    threading.Thread(target=serve, args=(srv,), daemon=True).start()
    srv2 = socket.socket(); srv2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv2.bind(("127.0.0.1", 0)); srv2.listen(1)
    threading.Thread(target=serve, args=(srv2, SEEN_L), daemon=True).start()
    os.environ["HF_SPLIT_LANE_PORT"] = str(srv2.getsockname()[1])
    ext.mb_init(42 * 8, "127.0.0.1", srv.getsockname()[1], 3 | 4)
    res["lane_info_init"] = ext.mb_lane_info(); res["lane_connected_ok"] = res["lane_info_init"][:2] == [1, 1]''')
rep('''    SEEN.clear(); r0 = ext.mb_stats()''', '''    SEEN.clear(); SEEN_L.clear(); r0 = ext.mb_stats()''')
rep('''    res["order"] = SEEN[:]
    res["order_ok"] = [s[0] for s in SEEN] == [3, 3, 4] if n_r else [s[0] for s in SEEN] == [3, 4]''', '''    res["order"] = SEEN[:]; res["order_lane"] = SEEN_L[:]
    res["order_ok"] = [s[0] for s in SEEN] == [3, 4] and ([s[0] for s in SEEN_L] == [3] if n_r else SEEN_L == [])
    res["flags_ok"] = all(s[2] == 7 for s in SEEN) and all(s[2] == 5 for s in SEEN_L)   # heartbeat bit off on the lane''')
rep('''    res["off_order_ok"] = [s[0] for s in SEEN] == [5, 6]; res["off_ok"] = close(o2, ymain) and torch.equal(m, idm)''',
'''    res["off_order_ok"] = [s[0] for s in SEEN] == [5, 6]; res["off_ok"] = close(o2, ymain) and torch.equal(m, idm)
    # 3b. lane switched off: hook_late single-lane order main L, late L, main L+1 on the main server
    late.fill_(1); ext.mb_set_lane(0); SEEN.clear(); SEEN_L.clear(); o1.zero_(); o2.zero_(); m = idm.clone()
    step(7, o1, o2, m); torch.cuda.synchronize(); time.sleep(0.05)
    res["laneoff_order_ok"] = [s[0] for s in SEEN] == ([7, 7, 8] if n_r else [7, 8]) and SEEN_L == []
    res["laneoff_ok"] = close(o1, ymain) and close(o2, ymain + ylate)
    ext.mb_set_lane(1)
    # 3c. prefill chunk in slot li*8+1 (layer | 0x100) stays on the main lane while the lane is on
    SEEN.clear(); SEEN_L.clear(); op = torch.zeros_like(o1)
    ext.mb_pack(12 * 8 + 1, 12 | 0x100, x, ids, w, rem_all, none, 0); ext.mb_wait_add(12 * 8 + 1, op, none, 0); torch.cuda.synchronize(); time.sleep(0.05)
    res["prefill_main_ok"] = [s[0] for s in SEEN] == [12] and SEEN_L == [] and close(op, expected(ids.cpu(), w.cpu(), torch.ones(288, dtype=torch.bool)))''')
rep('''    for f in (1, 0, 1):
        late.fill_(f); gr.replay(); torch.cuda.synchronize()
        res[f"graph_late{f}"] = close(og1, ymain) and close(og2, ymain + (ylate if f else 0))''', '''    for i, (f, ln) in enumerate(((1, 1), (0, 1), (1, 0), (1, 1))):
        late.fill_(f); ext.mb_set_lane(ln); SEEN.clear(); SEEN_L.clear(); gr.replay(); torch.cuda.synchronize(); time.sleep(0.02)
        res[f"graph{i}_late{f}_lane{ln}"] = close(og1, ymain) and close(og2, ymain + (ylate if f else 0)) and (len(SEEN_L) == (1 if f and ln and n_r else 0))
    res["lane_info_end"] = ext.mb_lane_info(); res["lane_count_ok"] = res["lane_info_end"][2] == (3 if n_r else 0)''')
open(d + "/test_lane.py", "w").write(s)
print("written")
