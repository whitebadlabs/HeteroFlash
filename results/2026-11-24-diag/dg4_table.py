import json
a=json.load(open("q_dg4_top4_vs_q8_bal.json")); b=json.load(open("q_dg4_top8_vs_q8_bal.json"))
for k in a:
    x,y=a[k]["kld_mean"],b[k]["kld_mean"]
    print("| %s | %.4f | %.4f | %.4f | %.0f%% | %.3f / %.3f |" % (k,x,y,x-y,100*(x-y)/x,a[k]["same_top"],b[k]["same_top"]))
s0,s1=(json.load(open("q_dg4_top8_stats%d.json"%i)) for i in (0,1))
p0,p1=s0["per_layer_calls_U_cap_R"],s1["per_layer_calls_U_cap_R"]
c=sum(p1[k][0]-p0[k][0] for k in p0)
print("top8 mean_picks/layer-window", sum(p1[k][6]-p0[k][6] for k in p0)/c, "cpu", sum(p1[k][7]-p0[k][7] for k in p0)/c)
