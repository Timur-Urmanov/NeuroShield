"""Robustness of the DE optimum: discretisation (NL, dt) and control perturbations."""
import json, os, sys
import numpy as np
from common import BASE, evaluate, DAT
S = json.load(open(os.path.join(DAT, "strategies.json")))
opt = {k: (float(v) if not isinstance(v, int) else v) for k, v in S["optimum_flex"]["ctrl"].items()}
out = dict(ctrl=opt, disc=[], pert=[])
for NL, dt in [(6, 2.5e-4), (8, 2.5e-4), (8, 1.25e-4), (12, 1.25e-4), (16, 1e-4)]:
    r = evaluate((dict(BASE, NL=NL), opt, 80.0, dict(dt=dt)))
    out["disc"].append(dict(NL=NL, dt=dt, clear=r.get("max_clear"), frac=r.get("max_frac_out"), err=r.get("error")))
    print(out["disc"][-1], flush=True)
for k in ["gam1", "gam2", "d_switch", "curv_amp", "curv_t0", "gam_post"]:
    for f in [-0.2, -0.1, 0.1, 0.2]:
        c = dict(opt); base = c[k] if c[k] != 0 else 1.0
        c[k] = c[k] + f * base
        if k == "gam2": c[k] = min(c[k], 90.0)
        r = evaluate((BASE, c, 80.0, dict(dt=2.5e-4)))
        out["pert"].append(dict(param=k, rel=f, value=c[k], clear=r.get("max_clear")))
        print(out["pert"][-1], flush=True)
for name, c in [("без прогиба", dict(opt, curv_amp=0.0)), ("без ласт после выхода", dict(opt, flip_after_exit=0)),
                ("без подтягивания (gam2=gam1)", dict(opt, gam2=opt["gam1"]))]:
    r = evaluate((BASE, c, 80.0, dict(dt=2.5e-4))); out["pert"].append(dict(param=name, clear=r.get("max_clear")))
    print(name, r.get("max_clear"), flush=True)
r = evaluate((dict(BASE, NL=1), opt, 80.0, dict(dt=2.5e-4))); out["rigid"] = r.get("max_clear"); print("rigid", out["rigid"])
json.dump(out, open(os.path.join(DAT, "robust_opt.json"), "w"), indent=1, default=float)
