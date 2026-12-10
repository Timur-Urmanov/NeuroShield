"""Phase III §5: revalidation on modern breaching animals with the V3 mechanisms.
Per-species biology (composition, lungs, muscle temperature, aerobic ceiling) is INDEPENDENT information
(see BIOLOGY.md, all values flagged as literature / assumption).  The single calibrated quantity is the
global muscle work-capacity multiplier k_W:
   calibration set 1: humpback max exit speed 8.9 m/s (29 m, 70 deg)            [Segre 2020]
   calibration set 2: humpback + white shark max exit speeds (8.9, 6.5 m/s) jointly (log least squares)
   validation: minke, basking shark, spotted dolphin, humpback full/partial ratio, white shark under set 1.
Outputs data/validation3.json, figs/v3_validation.png
"""
import os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate
from common3 import FIG, DAT, save, pmap, evaluate

T0 = time.time()
COMMON = dict(muscle_frac=0.30, k_swim=1.5, form=1.25, eta_3d=0.85, CL_stall=1.5, NL=8, Ns=208, E_eff=2.0e7,
              contour=True, lungs=True, physiology=True)

# per-species biology: (literature range / assumption flags are in BIOLOGY.md)
BIO = {
    "humpback": dict(f_bone=0.10, rho_bone=1500.0, f_fat=0.25, rho_fat=930.0, TLC=0.030, fill=1.0,
                     phys=dict(T_m=36.0, VO2max=12.0, MR_dive=1.5)),
    "minke": dict(f_bone=0.10, rho_bone=1500.0, f_fat=0.20, rho_fat=930.0, TLC=0.035, fill=1.0,
                  phys=dict(T_m=36.0, VO2max=15.0, MR_dive=2.0)),
    "basking shark": dict(f_bone=0.05, rho_bone=1100.0, f_fat=0.20, rho_fat=860.0, TLC=0.0, fill=0.0,
                          phys=dict(T_m=15.0, VO2max=3.0, MR_dive=0.5)),
    "white shark": dict(f_bone=0.05, rho_bone=1100.0, f_fat=0.12, rho_fat=920.0, TLC=0.0, fill=0.0,
                        phys=dict(T_m=26.0, VO2max=8.0, MR_dive=1.5)),
    "spotted dolphin": dict(f_bone=0.08, rho_bone=1800.0, f_fat=0.18, rho_fat=930.0, TLC=0.070, fill=0.6,
                            phys=dict(T_m=37.0, VO2max=30.0, MR_dive=4.0)),
    "mosasaur A": dict(phys=dict(T_m=22.0, VO2max=3.0, MR_dive=0.3)),
    "mosasaur D": dict(phys=dict(T_m=36.0, VO2max=35.0, MR_dive=3.0)),
}
GEOM = {
    "humpback": dict(L=13.0, mass=30000.0, profile="whale", hw=1.0, fs=0.30, fc=0.08, S_fore=6.4, x_fore=0.30, flex=1.5),
    "minke": dict(L=8.0, mass=6000.0, profile="whale", hw=1.0, fs=0.27, fc=0.08, S_fore=0.84, x_fore=0.25, flex=1.5),
    "basking shark": dict(L=8.0, mass=2700.0, profile="shark", hw=1.3, fs=0.25, fc=0.07, S_fore=1.2, x_fore=0.30, flex=0.3),
    "white shark": dict(L=4.5, mass=1000.0, profile="shark", hw=1.3, fs=0.27, fc=0.08, S_fore=0.5, x_fore=0.30, flex=0.3),
    "spotted dolphin": dict(L=2.0, mass=100.0, profile="whale", hw=1.0, fs=0.25, fc=0.07, S_fore=0.07, x_fore=0.25, flex=1.5),
}
OBS = {
    "humpback": dict(depth=29.0, angle=70.0, v_mean=6.1, v_sd=1.8, v_max=8.9),
    "minke": dict(depth=20.0, angle=60.0, v_mean=2.7, v_sd=0.6, v_max=3.4),
    "basking shark": dict(depth=28.0, angle=76.0, v_mean=5.0, v_sd=0.6, v_max=5.7),
    "white shark": dict(depth=20.0, angle=70.0, v_mean=4.8, v_sd=None, v_max=6.5),
    "spotted dolphin": dict(depth=None, angle=45.0, v_mean=8.2, v_sd=None, v_max=None),
}


def species(name, k_W, active=1.0, v2_only=False):
    if name.startswith("mosasaur"):
        s = dict(COMMON, L=13.0, mass=8000.0, fin_span=2.0, fin_chord=0.8, heave=1.3, flex=0.5, f_max=1.0)
    else:
        g = GEOM[name]; L = g["L"]
        s = dict(COMMON, L=L, mass=g["mass"], profile=g["profile"], hw=g["hw"], fin_span=g["fs"] * L,
                 fin_chord=g["fc"] * L, heave=0.1 * L, S_fore=g["S_fore"], x_fore=g["x_fore"], S_hind=0.0,
                 flex=g["flex"], fin_block=0.12, f_max=(L / 13.0) ** -0.87)
    b = dict(BIO[name]); ph = dict(b.pop("phys")); ph.update(k_W=k_W, active_frac=active)
    s.update(b); s["phys"] = ph
    if v2_only:
        s.update(lungs=False, physiology=False, phys=None)
    return s


def dt_for(L): return 2.5e-4 * min(1.0, L / 13.0)


def job(name, k_W, active=1.0, angle=None, **kw):
    o = OBS.get(name, dict(depth=29.0, angle=70.0))
    s = species(name, k_W, active, **kw)
    ang = angle or o["angle"]
    ru = o["depth"] / np.sin(np.radians(ang)) if o.get("depth") else 6.0 * s["L"]
    return (s, dict(gam1=ang, attitude_on=0), float(ru), dict(dt=dt_for(s["L"])))


def vexit(name, k_W):
    return evaluate(job(name, k_W))["v_head_exit"]


def calibrate(target_fn, lo=0.5, hi=60.0):
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        if target_fn(mid) < 0: lo = mid
        else: hi = mid
    return float(np.sqrt(lo * hi))


if __name__ == "__main__":
    OUT = {}
    # composition check
    OUT["densities"] = {n: dict(rho_mean=float(Animal(**species(n, 1.0)).rho_mean),
                                rho_tissue=float(Animal(**species(n, 1.0)).rho_tissue)) for n in BIO}
    print(OUT["densities"], flush=True)
    # ---------------- calibration 1
    k1 = calibrate(lambda k: vexit("humpback", k) - 8.9)
    # ---------------- calibration 2: joint humpback + white shark
    ks = np.exp(np.linspace(np.log(0.5), np.log(60), 25))
    rr = pmap([job(n, k) for n in ["humpback", "white shark"] for k in ks])
    vh = np.array([r["v_head_exit"] for r in rr[:25]]); vw = np.array([r["v_head_exit"] for r in rr[25:]])
    cost = np.log(np.maximum(vh, 0.1) / 8.9) ** 2 + np.log(np.maximum(vw, 0.1) / 6.5) ** 2
    k2 = float(ks[np.argmin(cost)])
    OUT["calibration"] = dict(k_W_set1=k1, k_W_set2=k2, scan_kW=ks.tolist(), v_humpback=vh.tolist(), v_white=vw.tolist())
    print("k_W set1", k1, "set2", k2, flush=True)
    names = ["humpback", "minke", "basking shark", "white shark", "spotted dolphin", "mosasaur A", "mosasaur D"]
    pred = {}
    for tag, k in [("set1", k1), ("set2", k2)]:
        res = pmap([job(n, k) for n in names])
        for n, r in zip(names, res):
            an = Animal(**species(n, k))
            pred.setdefault(n, {})[tag] = dict(r, cap_W_per_kg=float(an.P_cap_max / an.m_act), f_opt=float(an.f_cap_opt),
                                              mech_W_per_kg=float(an.P_max / an.m_act), obs=OBS.get(n))
            print(tag, f"{n:16s} v={r['v_head_exit']:.2f} clear={r['max_clear']:+.2f} frac={r['max_frac_out']:.2f} "
                  f"cap={an.P_cap_max/an.m_act:.0f} W/kg f_opt={an.f_cap_opt:.2f} obs={OBS.get(n)}", flush=True)
    OUT["pred"] = pred
    # ---------------- mechanism attribution for the discrepancies: same species, mechanisms added one at a time
    attrib = {}
    for n in ["humpback", "minke", "basking shark", "white shark", "spotted dolphin"]:
        rows = {}
        base = species(n, k1)
        variants = {
            "v2 (P=const 90 Вт/кг, ρ 1030)": dict(base, lungs=False, physiology=False, contour=False, phys=None, P_spec=90.0),
            "+контур": dict(base, lungs=False, physiology=False, phys=None, P_spec=90.0),
            "+состав/лёгкие": dict(base, physiology=False, phys=None, P_spec=90.0),
            "+физиология (V3)": base,
        }
        o = OBS[n]
        jobs = []
        for vn, s in variants.items():
            ru = o["depth"] / np.sin(np.radians(o["angle"])) if o.get("depth") else 6.0 * s["L"]
            jobs.append((s, dict(gam1=o["angle"], attitude_on=0), float(ru), dict(dt=dt_for(s["L"]))))
        for vn, r in zip(variants, pmap(jobs)):
            rows[vn] = dict(v=r["v_head_exit"], clear=r["max_clear"], frac=r["max_frac_out"])
        attrib[n] = rows
        print("attrib", n, rows, flush=True)
    OUT["attribution"] = attrib
    # ---------------- humpback: effort (recruited fraction) x angle -> criteria -> predicted breach-type ratio
    angs = [20, 35, 50, 65, 80]; effs = [0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0]
    jobs = [job("humpback", k1, e, angle=a) for a in angs for e in effs]
    rr = pmap(jobs)
    sc = [dict(angle=a, effort=e, v=r["v_head_exit"], frac=r["max_frac_out"], clear=r["max_clear"])
          for (a, e), r in zip([(a, e) for a in angs for e in effs], rr)]
    OUT["humpback_scan"] = sc
    rng = np.random.default_rng(0)
    vs = rng.normal(6.1, 1.8, 20000); aa = rng.uniform(14, 82, 20000)
    frac_pred = {}
    for crit, key, thr in [("head", "frac", 0.0), (">40%", "frac", 0.4), (">80%", "frac", 0.8),
                           ("полный контур", "clear", 0.0), ("зазор ≥0.1L", "clear", 1.3)]:
        vc = []
        for a in angs:
            rows = sorted([s for s in sc if s["angle"] == a], key=lambda s: s["v"])
            v = np.array([s["v"] for s in rows]); q = np.array([s[key] for s in rows]) - thr
            c = None
            for i in range(1, len(v)):
                if q[i - 1] <= 0 < q[i]: c = v[i - 1] + (v[i] - v[i - 1]) * (-q[i - 1]) / (q[i] - q[i - 1]); break
            if c is None: c = 0.0 if q[0] > 0 else np.inf
            vc.append(c)
        frac_pred[crit] = dict(vcrit=vc, fraction=float(np.mean(vs > np.interp(aa, angs, vc))))
    OUT["humpback_breach_fraction"] = dict(pred=frac_pred, obs_full_over_all=105 / 144,
                                           note="observed: 105 'full' / 39 partial (Segre 2020 definition)")
    print("humpback fractions", {k: v["fraction"] for k, v in frac_pred.items()}, flush=True)
    save(OUT, "validation3.json")
    # ---------------- figure
    fig, axs = plt.subplots(1, 3, figsize=(20, 5.5))
    a = axs[0]
    nn = ["humpback", "minke", "basking shark", "white shark", "spotted dolphin"]
    x = np.arange(len(nn))
    for j, (tag, c) in enumerate([("set1", "C0"), ("set2", "C1")]):
        a.bar(x + 0.25 * (j - 0.5), [pred[n][tag]["v_head_exit"] for n in nn], 0.25, color=c,
              label="V3, калибровка " + ("1 (кит)" if tag == "set1" else "2 (кит+белая акула)"))
    for i, n in enumerate(nn):
        o = OBS[n]
        if o["v_max"]: a.plot(i, o["v_max"], "kv", ms=10)
        a.errorbar(i, o["v_mean"], yerr=o["v_sd"] or 0, fmt="ko")
    a.set_xticks(x); a.set_xticklabels(nn, rotation=10); a.set_ylabel("скорость выхода, м/с")
    a.set_title("максимальное усилие V3 vs наблюдения (● среднее±SD, ▼ максимум)"); a.legend(fontsize=8)
    a = axs[1]
    for i, n in enumerate(nn):
        rows = attrib[n]
        a.plot(range(4), [rows[v]["v"] for v in rows], "o-", label=n)
    a.set_xticks(range(4)); a.set_xticklabels(list(attrib["humpback"]), rotation=12, fontsize=8)
    a.set_ylabel("скорость выхода, м/с (калибровка 1)"); a.legend(fontsize=8); a.set_title("вклад механизмов")
    a = axs[2]
    crits = list(frac_pred)
    a.bar(range(len(crits)), [frac_pred[c]["fraction"] for c in crits])
    a.axhline(105 / 144, color="r", ls="--", label="наблюдаемая доля «полных» (Segre 2020)")
    a.set_xticks(range(len(crits))); a.set_xticklabels(crits); a.set_ylabel("предсказанная доля прыжков горбача")
    a.legend(fontsize=8); a.set_title("критерий решает: доля «полных» прыжков")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_validation.png"), dpi=110); plt.close(fig)
    print("done", time.time() - T0)
