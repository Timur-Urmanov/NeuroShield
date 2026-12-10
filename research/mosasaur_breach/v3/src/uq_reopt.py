"""Supplement to uncertainty3.py: the strategies re-optimised with the V3 mechanisms (reopt3_*.json) evaluated on the
same 160 correlated parameter samples.  Adds key 'reopt_strategies' and 'strategy_A_with_reopt' to uncertainty3.json."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common3 import save, load, pmap
from uncertainty3 import sample, animal_kw, N

if __name__ == "__main__":
    U = load("uncertainty3.json")
    S = sample(U["N"])
    strats = {}
    for name in ["phys_D", "phys_A", "lungs_P120"]:
        try:
            d = load("reopt3_%s.json" % name); strats["переоптимум " + name] = (d["ctrl"], d["runup"])
        except Exception:
            pass
    out = {}
    clear_all = np.array([s["clear"] for s in U["samples"]])          # N x 8 original strategies
    Ls = np.array([s["L"] for s in S])
    for sn, (ctrl, ru) in strats.items():
        jobs = []
        for s in S:
            akw, dt = animal_kw(s)
            jobs.append((akw, ctrl, ru * s["L"] / 13.0, dict(dt=dt * min(1, s["L"] / 13))))
        rr = pmap(jobs)
        c = np.array([r["max_clear"] for r in rr]); f = np.array([r["max_frac_out"] for r in rr])
        out[sn] = dict(head=float(np.mean(f > 0)), gt40=float(np.mean(f > 0.4)), gt80=float(np.mean(f > 0.8)),
                       full=float(np.mean(c > 0)), margin=float(np.mean(c > 0.1 * Ls)),
                       p10=float(np.percentile(c, 10)), median=float(np.median(c)), clear=c.tolist())
        clear_all = np.c_[clear_all, c]
        print(sn, {k: v for k, v in out[sn].items() if k != "clear"}, flush=True)
    U["reopt_strategies"] = out
    best = clear_all.max(1)
    U["strategy_A_with_reopt"] = dict(full=float(np.mean(best > 0)), median=float(np.median(best)),
                                      p10=float(np.percentile(best, 10)))
    print("A with reopt", U["strategy_A_with_reopt"])
    save(U, "uncertainty3.json")
