"""Follow-ups of unexpected findings: (1) pull-up depth beyond DE bound, (2) non-monotonic run-up effect."""
import json, os
import numpy as np
from common import BASE, evaluate, DAT
out = {}
S = json.load(open(os.path.join(DAT, "strategies.json")))
opt = dict(S["optimum_flex"]["ctrl"])
rows = []
for ds in [0, 2, 4, 6, 8, 10, 12, 15, 20]:
    for tag, akw in [("flex", BASE), ("rigid", dict(BASE, NL=1))]:
        r = evaluate((akw, dict(opt, d_switch=float(ds)), 80.0, dict(dt=2.5e-4)))
        rows.append(dict(d_switch=ds, body=tag, clear=r.get("max_clear"), v=r.get("v_head_exit"), pitch=r.get("pitch_exit")))
        print(rows[-1], flush=True)
out["pullup_depth"] = rows
rows = []
for ru in [8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 120]:
    for ctrl_name, c in [("60+flip", dict(gam1=60, flip_after_exit=1, gam_post=40)), ("40+flip", dict(gam1=40, flip_after_exit=1, gam_post=0)),
                         ("optimum", opt), ("vertical", dict(gam1=90))]:
        r = evaluate((BASE, c, float(ru), dict(dt=2.5e-4)))
        rows.append(dict(runup=ru, ctrl=ctrl_name, clear=r.get("max_clear"), v=r.get("v_head_exit"), pitch=r.get("pitch_exit"),
                         E=r.get("E_at_maxclear")))
        print(rows[-1], flush=True)
out["runup"] = rows
json.dump(out, open(os.path.join(DAT, "explore_extra.json"), "w"), indent=1, default=float)
