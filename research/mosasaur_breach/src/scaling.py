"""§4  Scale effects.
A: fixed geometry (13 m), body density varied -> mass, buoyancy; muscle power fixed (same musculature).
   A2: same but muscle power proportional to mass (fixed specific power).
B: geometric similarity 3-18 m: M~L^3, areas~L^2, fin~L, I~L^5, P=M*f_m*P_spec.
   variants: f_max ~ L^-0.87 (Sato et al. 2007) with P_spec const ('limited specific power'),
             'work-loop': P_spec ~ f_max ~ L^-0.87, run-up = 6 L or 80 m.
"""
import json, os, time
import numpy as np
from common import BASE, scaled, pmap, DAT
from flex import RHO, G

STRATS = {"vertical": dict(gam1=90), "45deg": dict(gam1=45),
          "40deg+flippers": dict(gam1=40, flip_after_exit=1, gam_post=20)}


def jobs_for(akw, runup, dt):
    return [(akw, c, runup, dict(dt=dt)) for c in STRATS.values()]


if __name__ == "__main__":
    t0 = time.time(); OUT = {}
    # ---------------- A
    from common import animal
    a0 = animal(**BASE); R0 = a0.R; P0 = a0.P_max
    rows = []; jobs = []; meta = []
    for rho in np.arange(950, 1151, 25):
        M = rho * a0.V
        for variant in ("P fixed", "P ~ M"):
            Ps = P0 / (M * 0.3) if variant == "P fixed" else BASE["P_spec"]
            akw = dict(BASE, R=R0, rho_b=float(rho), mass=float(M), P_spec=float(Ps))
            for sname, c in STRATS.items():
                jobs.append((akw, c, 80.0, dict(dt=2.5e-4))); meta.append(dict(rho=float(rho), M=float(M), variant=variant, strat=sname))
    res = pmap(jobs)
    OUT["A"] = [{**r, **m} for m, r in zip(meta, res)]
    print("A done", time.time() - t0, flush=True)
    json.dump(OUT, open(os.path.join(DAT, "scaling.json"), "w"), indent=1, ensure_ascii=False, default=float)
    # ---------------- B
    jobs = []; meta = []
    Ls = [3, 4, 5, 6, 8, 10, 12, 13, 14, 16, 18]
    for L in Ls:
        dt = 2.5e-4 * min(1.0, L / 13.0)
        for variant, kw in [("Pspec const, f~L^-0.87", dict(f_exp=-0.87, Pspec_exp=0.0)),
                            ("work-loop: Pspec~L^-0.87", dict(f_exp=-0.87, Pspec_exp=-0.87)),
                            ("Pspec const, f const", dict(f_exp=0.0, Pspec_exp=0.0))]:
            akw = scaled(L, **kw)
            for ru_name, ru in [("6L", 6.0 * L), ("80 m", 80.0)]:
                for sname, c in STRATS.items():
                    jobs.append((akw, c, ru, dict(dt=dt)))
                    meta.append(dict(L=L, variant=variant, runup=ru_name, strat=sname))
    res = pmap(jobs)
    OUT["B"] = [{**r, **m} for m, r in zip(meta, res)]
    json.dump(OUT, open(os.path.join(DAT, "scaling.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print("B done", time.time() - t0, flush=True)
