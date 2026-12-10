"""Monte-Carlo propagation of parameter uncertainty for the 13 m mosasaur (best simple strategy and vertical).
Priors are deliberately broad and stated explicitly; nothing is tuned to a desired outcome."""
import json, os, time
import numpy as np
from common import BASE, pmap, DAT

PRIORS = {   # name: (sampler description, function)
    "mass":      ("lognormal, median 8 t, 90% 5.5-11.5 t", lambda r: 8000 * np.exp(r.normal(0, 0.22))),
    "P_spec":    ("lognormal, median 120 W/kg muscle, 90% 55-260", lambda r: 120 * np.exp(r.normal(0, 0.47))),
    "muscle_frac": ("uniform 0.25-0.40", lambda r: r.uniform(0.25, 0.40)),
    "f_max":     ("uniform 0.7-1.3 Hz", lambda r: r.uniform(0.7, 1.3)),
    "k_swim":    ("uniform 1.0-3.0", lambda r: r.uniform(1.0, 3.0)),
    "CL_stall":  ("uniform 1.2-1.8", lambda r: r.uniform(1.2, 1.8)),
    "eta_3d":    ("uniform 0.75-0.95", lambda r: r.uniform(0.75, 0.95)),
    "wave_amp":  ("uniform 0-8", lambda r: r.uniform(0.0, 8.0)),
    "Cd_n":      ("uniform 0.5-1.2", lambda r: r.uniform(0.5, 1.2)),
    "flex":      ("uniform 0.2-1.0 rad", lambda r: r.uniform(0.2, 1.0)),
    "fin_span":  ("uniform 1.6-2.6 m", lambda r: r.uniform(1.6, 2.6)),
    "rho_b":     ("uniform 1010-1060 kg/m3", lambda r: r.uniform(1010, 1060)),
}
N = 240
if __name__ == "__main__":
    t0 = time.time(); r = np.random.default_rng(42)
    samples = []
    for i in range(N):
        s = {k: float(f(r)) for k, (_, f) in PRIORS.items()}
        samples.append(s)
    out = {}
    opt = json.load(open(os.path.join(DAT, "strategies.json")))["optimum_flex"]["ctrl"]
    for tag, ctrl in [("best", dict(gam1=40, flip_after_exit=1, gam_post=10)), ("vertical", dict(gam1=90)),
                      ("optimum", {k: float(v) for k, v in opt.items()})]:
        jobs = [(dict(BASE, **s), ctrl, 80.0, dict(dt=2.5e-4)) for s in samples]
        res = pmap(jobs)
        out[tag] = [dict(params=s, **rr) for s, rr in zip(samples, res)]
        ok = [x for x in out[tag] if "error" not in x]
        pf = np.mean([x["max_clear"] > 0 for x in ok])
        print(tag, "P(full clearance) =", pf, "n =", len(ok), flush=True)
    out["priors"] = {k: v[0] for k, v in PRIORS.items()}
    json.dump(out, open(os.path.join(DAT, "uncertainty.json"), "w"), indent=1, default=float)
    print("time", time.time() - t0)
