# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
import numpy as np
raw=open("/data/dsv4/out/routes_calib.bin","rb").read(); off=0; nonmono=[]; pos56=[]; srt56=[]; drop4_pos=[]; drop4_sorted=[]
while off < len(raw):
    il,T,nu=np.frombuffer(raw,np.int32,3,off); off+=12
    off+=4*T*nu; w=np.frombuffer(raw,np.float32,T*nu,off).reshape(T,nu); off+=4*T*nu
    if T<512 or il<3: continue
    nonmono.append(np.mean(np.any(np.diff(w,axis=1)>1e-7,axis=1)))
    s=w.sum(1,keepdims=True); ws=-np.sort(-w,1)
    pos56.append((w[:,4:]/s).sum(1).mean()); srt56.append((ws[:,4:]/s).sum(1).mean())
    drop4_pos.append((w[:,4:]/s).sum(1).mean()); drop4_sorted.append((ws[:,4:]/s).sum(1).mean())
    sel=set()
print("tokens with non-decreasing-violations in pick order: %.4f" % np.mean(nonmono))
print("weight share at positions 5-6: %.4f vs sorted ranks 5-6: %.4f" % (np.mean(pos56), np.mean(srt56)))
