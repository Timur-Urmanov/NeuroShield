"""Phase III finding: pitch-plane (directional) instability of the long inclined run-up and the dependence of v1/v2
results on the hand-over distance between the 1D run-up and the full multibody model (start_dist, default 2L).
Outputs data/stability.json, figs/v3_stability.png
"""
import os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate, unpack_record
from common3 import BASE2, OPT2, FIG, DAT, save, pmap

T0 = time.time()


def pitch_hist(args):
    lab, akw, ctrl, kw = args
    an = Animal(**akw)
    r = simulate(an, ctrl, runup=80.0, dt=2.5e-4, start_dist=80.0, rec_every=400, tmax=10, **kw)
    D = unpack_record(an, r["R"])
    th = np.degrees(np.arctan2(D["pts"][:, 0, 1] - D["pts"][:, -1, 1], D["pts"][:, 0, 0] - D["pts"][:, -1, 0]))
    sub = D["pts"][:, 0, 1] < 0
    return dict(label=lab, t=D["t"].tolist(), pitch=th.tolist(), CL=D["CL"].tolist(),
                max_pitch_submerged=float(th[sub].max()) if sub.any() else None, clear=float(r["max_clear"]))


if __name__ == "__main__":
    OUT = {}
    # 1. hand-over distance
    sds = [8, 12, 16, 20, 26, 32, 40, 52, 64, 80]
    jobs = [(BASE2, c, 80.0, dict(dt=2.5e-4, start_dist=float(s))) for c in (OPT2, dict(gam1=90), dict(gam1=45)) for s in sds]
    jobs += [(dict(BASE2, lungs=True, contour=True), c, 80.0, dict(dt=2.5e-4, start_dist=float(s))) for c in (OPT2, dict(gam1=90)) for s in sds]
    rr = pmap(jobs)
    names = ["v2: оптимум v2", "v2: вертикально", "v2: 45°", "V3 (лёгкие+контур): оптимум v2", "V3: вертикально"]
    OUT["start_dist"] = dict(sd=sds, **{nm: dict(clear=[r["max_clear"] for r in rr[k * 10:(k + 1) * 10]],
                                                 v=[r["v_head_exit"] for r in rr[k * 10:(k + 1) * 10]])
                                      for k, nm in enumerate(names)})
    print("start_dist done", time.time() - T0, flush=True)
    # 2. mechanism of the divergence (inclined 40.9 deg, whole 80 m in the full model)
    R = dict(BASE2, NL=1)
    cases = [
        ("жёсткое, без плавника, ρ=1030", R, dict(gam1=40.9, attitude_on=0), {}),
        ("жёсткое, без плавника, ρ=1025 (нет затравки)", dict(R, rho_b=1025.0), dict(gam1=40.9, attitude_on=0), {}),
        ("жёсткое + горизонт. лопасти", dict(R, fin_lift=True, fin_orient="horizontal"), dict(gam1=40.9, attitude_on=0), {}),
        ("гибкое + горизонт. лопасти", dict(BASE2, fin_lift=True, fin_orient="horizontal"), dict(gam1=40.9, attitude_on=0), {}),
        ("гибкое ×10 жёсткость + лопасти", dict(BASE2, E_eff=2e8, fin_lift=True, fin_orient="horizontal"), dict(gam1=40.9, attitude_on=0), {}),
        ("гибкое, без тяги (v0=8)", BASE2, dict(gam1=40.9, attitude_on=0), dict(thrust_on=0, v0=8.0)),
        ("гибкое + автопилот ластами", BASE2, dict(gam1=40.9), {}),
        ("гибкое + автопилот, ласты ×2", dict(BASE2, S_fore=2.0), dict(gam1=40.9), {}),
        ("мозазавр: вертик. плавник, крен 0", dict(BASE2, fin_lift=True, roll_model=True), dict(gam1=40.9), {}),
        ("мозазавр: вертик. плавник, крен 90°", dict(BASE2, fin_lift=True, roll_model=True),
         dict(gam1=40.9, roll=90, roll_depth=200, roll_rate=60), {}),
    ]
    from multiprocessing import Pool
    with Pool(4) as pool:
        H = pool.map(pitch_hist, cases)
    OUT["divergence"] = H
    for h in H: print(h["label"], h["max_pitch_submerged"], h["clear"], flush=True)
    save(OUT, "stability.json")
    fig, axs = plt.subplots(1, 2, figsize=(18, 6))
    a = axs[0]
    for nm in names:
        a.plot(sds, OUT["start_dist"][nm]["clear"], "o-", label=nm)
    a.axvline(26, color="k", ls=":", label="v1/v2: 2L")
    a.axhline(0, color="k", lw=.5); a.set_xlabel("дистанция полной модели до выхода (start_dist), м")
    a.set_ylabel("зазор, м (разгон 80 м)"); a.legend(fontsize=7)
    a.set_title("Результат зависит от точки передачи 1D-разгон → многозвенная модель")
    a = axs[1]
    for h in H:
        a.plot(h["t"], h["pitch"], label=h["label"])
    a.set_xlabel("t, с (весь разгон 80 м в полной модели)"); a.set_ylabel("тангаж тела, °"); a.set_ylim(0, 200)
    a.legend(fontsize=6); a.set_title("Расходимость по тангажу на наклонной траектории 40.9°")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_stability.png"), dpi=110); plt.close(fig)
    print("done", time.time() - T0)
