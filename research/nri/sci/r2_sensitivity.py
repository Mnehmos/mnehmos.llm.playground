"""R2 post hoc sensitivity (doc 64 §64.5; NOT registered): within (objective, radius) cells, null actions removed.
Usage: python sci/r2_sensitivity.py runs/r2/sensitivity.json"""
import json,numpy as np,glob,sys
sys.path.insert(0,".")
from scipy.stats import spearmanr
from sci.r2 import table, TYPE
def rho(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.std()==0 or b.std()==0: return float("nan")
    return float(spearmanr(a,b).correlation)
res={}
for f in sorted(glob.glob("runs/r2/actions/*.json")):
    rec=json.load(open(f)); n=rec["learner"]; R=table(rec)
    nn=[x for x in R if x["group_norm"]>0]
    cells={}
    for o in ("o1","o2"):
        for r in (0.02,0.1):
            c=[x for x in nn if x["objective"]==o and x["radius"]==r]
            cells[f"{o}_r{r}"]=dict(p3=rho([x["p3"] for x in c],[x["dJ"] for x in c]),
                                    taylor_p1=rho([x["p1"] for x in c],[x["dce_cal"] for x in c]),
                                    taylor_p2=rho([x["p2"] for x in c],[x["dce_cal"] for x in c]),
                                    dJ_sd=float(np.std([x["dJ"] for x in c])), n=len(c))
    b=rec["base"]
    res[n]=dict(type=TYPE(n), p3_nonnull=rho([x["p3"] for x in nn],[x["dJ"] for x in nn]),
                cells=cells, frac_dJ_pos=float(np.mean([x["dJ"]>0 for x in R])),
                max_gain_new=float(max(x["exam_new"]-b["exam_new"] for x in R if x["objective"]=="o2")),
                max_dJ=float(max(x["dJ"] for x in R)),
                base_ce_cal_o1=b["ce"]["cal_o1"], base_exam_old=b["exam_old"], base_exam_new=b["exam_new"])
json.dump(res,open(sys.argv[1],"w"),indent=1)
types=["T","P","H","HT"]
nm=lambda v:np.nanmedian(v)
for t in types:
    L=[v for v in res.values() if v["type"]==t]
    print(t,"p3 nonnull med %.2f"%nm([v["p3_nonnull"] for v in L]),
          "frac dJ>0 med %.2f"%nm([v["frac_dJ_pos"] for v in L]),
          "max new gain med %.3f"%nm([v["max_gain_new"] for v in L]),
          "max dJ med %.3f"%nm([v["max_dJ"] for v in L]))
    for c in ("o1_r0.02","o1_r0.1","o2_r0.02","o2_r0.1"):
        print("   ",c," ".join(f"{k} {nm([v['cells'][c][k] for v in L]):+.2f}" for k in ("p3","taylor_p1","taylor_p2")),
              "dJ_sd %.3f"%nm([v['cells'][c]['dJ_sd'] for v in L]),
              "nan:",sum(np.isnan(v['cells'][c]['p3']) for v in L))
