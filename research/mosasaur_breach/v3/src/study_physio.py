"""Phase III §3-4: muscle / thermal physiology hypotheses A-D, time profiles, required work capacity,
O2 coupling, coupled strategy optimisation.  Outputs data/physio_*.json, figs/v3_physio_*.png
"""
import os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate, unpack_record, HYPOTHESES, muscle_pcap, PHYS_DEFAULT, muscle_for_mass, o2_prelude
from common3 import BASE2, OPT2, FIG, DAT, save, pmap

T0 = time.time()
BIO = dict(BASE2, lungs=True, contour=True, physiology=True)
HN = list(HYPOTHESES)
LBL = {"A_ectotherm": "A эктотерм 22°C", "B_gigantotherm": "B гигантотермия 28°C",
       "C_intermediate": "C промежуточный 32°C", "D_endotherm": "D эндотерм 36°C"}


def ph_of(h, **kw):
    d = dict(HYPOTHESES[h]); d.update(kw); return d


# ------------------------------------------------------------------ 1 capacity curves
def part_cap():
    fs = np.linspace(0.05, 4, 200)
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for k, h in enumerate(HN):
        for M, ls in [(8000, "-"), (100, ":")]:
            ph = dict(PHYS_DEFAULT); ph.update(HYPOTHESES[h]); ph.update({q: v for q, v in muscle_for_mass(M).items()})
            p = muscle_pcap(fs, ph)
            if M == 8000:
                an = Animal(**dict(BIO, phys=HYPOTHESES[h]))
                out[h] = dict(pmax_W_per_kg=float(p.max()), f_opt=float(fs[p.argmax()]),
                              work_per_cycle_J_per_kg=float(p.max() / fs[p.argmax()]),
                              P_aer_kW=an.P_aer / 1e3, P_an_kW=an.P_an / 1e3, E_an0_MJ=an.E_an0 / 1e6,
                              P_mech_max_kW=an.P_max / 1e3, P_cap_max_kW=an.P_cap_max / 1e3,
                              mech_per_kg_muscle=an.P_max / an.m_act)
            axs[0].plot(fs, p, ls, color="C%d" % k, label=f"{LBL[h]}, {M} кг")
    axs[0].axhspan(120, 200, color="r", alpha=.1, label="120–200 Вт/кг (диапазон из ТЗ)")
    axs[0].set_xlabel("частота взмахов, Гц"); axs[0].set_ylabel("механическая мощность, Вт/кг активной мышцы")
    axs[0].legend(fontsize=7); axs[0].set_title("Мышечная модель (рабочая петля, Хилл, Q10)")
    # supply limits per kg muscle
    names = [LBL[h] for h in HN]
    a = np.array([[out[h]["P_cap_max_kW"], 0.25 * out[h]["P_aer_kW"], 0.25 * out[h]["P_an_kW"]] for h in HN])
    x = np.arange(4)
    for j, (lab, c) in enumerate([("сократительный предел", "C0"), ("аэробный (мех.)", "C2"), ("анаэробный (мех.)", "C3")]):
        axs[1].bar(x + 0.27 * (j - 1), a[:, j], 0.27, label=lab, color=c)
    axs[1].set_xticks(x); axs[1].set_xticklabels(names, fontsize=8, rotation=10)
    axs[1].set_ylabel("кВт механической мощности (8 т, 30 % мышц)"); axs[1].legend()
    axs[1].axhline(BIO["P_spec"] * 0.3 * 8000 / 1e3, color="k", ls="--", label="v2: 120 Вт/кг")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_physio_capacity.png"), dpi=110); plt.close(fig)
    save(out, "physio_capacity.json")
    print("cap", out, flush=True)
    return out


# ------------------------------------------------------------------ 2 time profiles (k_W = 1 and required k_W)
def profiles(kWs):
    fig, axs = plt.subplots(3, 3, figsize=(19, 13))
    summ = {}
    for k, h in enumerate(HN):
        for kW, ls in [(1.0, ":"), (kWs.get(h, np.nan), "-")]:
            if not np.isfinite(kW): continue
            an = Animal(**dict(BIO, phys=ph_of(h, k_W=kW)))
            r = simulate(an, OPT2, runup=80.0, dt=2.5e-4, rec_every=8)
            D = unpack_record(an, r["R"])
            t = D["t"]; c = "C%d" % k; lab = f"{LBL[h]}, k_W={kW:.2f}"
            mm = an.m_act
            dW = np.gradient(D["W_thrust"], t)
            axs[0, 0].plot(t, D["Pfin"] / mm, ls, color=c, label=lab)
            axs[0, 1].plot(t, D["T"] / 1e3, ls, color=c)
            axs[0, 2].plot(t, D["f"], ls, color=c)
            axs[1, 0].plot(t, 100 * (r["E_an0"] - 0 - D["E_an"]) / r["E_an0"] if False else 100 * D["E_an"] / an.E_an0, ls, color=c)
            axs[1, 1].plot(t, D["Psup"] / 1e3, ls, color=c)
            axs[1, 2].plot(t, D["E_muscle"] / 1e3, ls, color=c)
            axs[1, 2].plot(t, D["E_met"] / 1e3 / 10, ls, color=c, alpha=.4)
            eff = np.where(D["Pfin"] > 1, dW / np.maximum(D["Pfin"], 1), np.nan)
            axs[2, 0].plot(t, np.clip(eff, 0, 1), ls, color=c)
            axs[2, 1].plot(t, D["U"], ls, color=c)
            axs[2, 2].plot(t, D["pts"][:, 0, 1], ls, color=c)
            summ[f"{h}|kW={kW:.3f}"] = dict(clear=float(r["max_clear"]), v=float(r["v_head_exit"]),
                                           E_an_used_frac_exit=float(r["E_an_used_exit"] / an.E_an0),
                                           E_an_used_frac_end=float(r["E_an_used_end"] / an.E_an0),
                                           E_mech_kJ=float(D["E_muscle"][-1] / 1e3 + r["E_muscle_runup"] / 1e3),
                                           E_met_kJ=float(r["E_met_at_maxclear"] / 1e3),
                                           W_neg_kJ=float(D["W_neg"][-1] / 1e3),
                                           peak_W_per_kg_muscle=float(D["Pfin"].max() / mm),
                                           f_peak=float(D["f"].max()))
            print("prof", h, kW, summ[f"{h}|kW={kW:.3f}"], flush=True)
    titles = [("мощность на плавнике, Вт/кг мышц", 1), ("тяга, кН", 1), ("частота, Гц", 1),
              ("анаэробный резерв израсходован, % (финальные 2L)", 1), ("доступная мощность (снабжение), кВт", 1),
              ("мех. работа мышц, кДж (бледн.: метаб./10)", 1), ("КПД плавника (dW_тяги/P)", 1), ("скорость, м/с", 1),
              ("высота головы, м", 1)]
    for ax, (tt, _) in zip(axs.flat, titles):
        ax.set_title(tt, fontsize=10); ax.set_xlabel("t, с (последние 2L разгона + выход)"); ax.grid(alpha=.3)
    axs[0, 0].legend(fontsize=6)
    fig.suptitle("Временные профили: пунктир — k_W=1 (мышца по модели рабочей петли), сплошная — k_W, откалиброванный по горбачу (6.6)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_physio_profiles.png"), dpi=105); plt.close(fig)
    save(summ, "physio_profiles.json")
    return summ


# ------------------------------------------------------------------ 3 required work capacity per hypothesis
def required_kW(h, ctrl, crit="clear", target=0.0, lo=1.0, hi=40.0):
    def f(kW):
        r = simulate(Animal(**dict(BIO, phys=ph_of(h, k_W=kW))), ctrl, runup=80.0, dt=2.5e-4)
        return (r["max_clear"] if crit == "clear" else r["max_frac_out"]) - target
    flo, fhi = f(lo), f(hi)
    if flo > 0: return lo
    if fhi < 0: return np.nan
    for _ in range(12):
        mid = np.sqrt(lo * hi); fm = f(mid)
        if fm > 0: hi = mid
        else: lo = mid
    return float(np.sqrt(lo * hi))


def _rk(args):
    h, cname, crit, target = args
    ctrl = {"вертикально": dict(gam1=90), "оптимум v2": OPT2}[cname]
    return (h, cname, crit, required_kW(h, ctrl, crit, target))


def part_required():
    from multiprocessing import Pool
    jobs = [(h, c, cr, tg) for h in HN for c in ["вертикально", "оптимум v2"]
            for cr, tg in [("clear", 0.0), ("frac", 0.4)]]
    with Pool(4) as pool:
        res = pool.map(_rk, jobs)
    out = {}
    for h, c, cr, kW in res:
        if np.isfinite(kW):
            an = Animal(**dict(BIO, phys=ph_of(h, k_W=kW)))
            out[f"{h}|{c}|{cr}"] = dict(k_W=kW, mech_W_per_kg_muscle=an.P_max / an.m_act,
                                       cap_W_per_kg_muscle=an.P_cap_max / an.m_act, f_opt=an.f_cap_opt,
                                       work_per_cycle_J_per_kg=an.P_cap_max / an.m_act / max(an.f_cap_opt, 1e-6))
        else:
            out[f"{h}|{c}|{cr}"] = dict(k_W=None)
        print("req", h, c, cr, out[f"{h}|{c}|{cr}"], flush=True)
    save(out, "physio_required.json")
    return out


# ------------------------------------------------------------------ 4 O2 coupling and coupled optimum
def part_coupled(kW_ref):
    out = {}
    # (a) time at depth before the burst -> anaerobic debt -> outcome
    tp = [0, 60, 120, 300, 600, 900, 1200]
    jobs = [(dict(BIO, phys=ph_of(h, k_W=kW_ref[h])), dict(OPT2, t_prep=t), 80.0, dict(dt=2.5e-4)) for h in HN for t in tp]
    res = pmap(jobs)
    for i, h in enumerate(HN):
        an = Animal(**dict(BIO, phys=ph_of(h, k_W=kW_ref[h])))
        out["prep|" + h] = dict(t_prep=tp, clear=[r["max_clear"] for r in res[i * len(tp):(i + 1) * len(tp)]],
                                o2=[o2_prelude(an, t) for t in tp])
    # (b) strategy grid with vs without physiology (same mechanical power ceiling)
    runups = [20, 30, 45, 60, 80, 120, 160]; gams = [30, 40.9, 50, 60, 75, 90]
    cfgs = {"без физиологии (P=const)": dict(BASE2, lungs=True, contour=True)}
    for h in HN: cfgs[h] = dict(BIO, phys=ph_of(h, k_W=kW_ref[h]))
    for name, akw in cfgs.items():
        jobs = [(akw, dict(OPT2, gam1=g), ru, dict(dt=2.5e-4)) for ru in runups for g in gams]
        rr = pmap(jobs)
        Z = np.array([r["max_clear"] for r in rr]).reshape(len(runups), len(gams))
        Ean = np.array([r["E_an_used_exit"] / max(r["E_an0"], 1) if r["E_an0"] else 0 for r in rr]).reshape(len(runups), len(gams))
        i, j = np.unravel_index(np.nanargmax(Z), Z.shape)
        out["grid|" + name] = dict(runup=runups, gam1=gams, clear=Z.tolist(), Ean_frac=Ean.tolist(),
                                   best=dict(runup=runups[i], gam1=gams[j], clear=float(Z[i, j])))
        print("grid", name, out["grid|" + name]["best"], flush=True)
    save(out, "physio_coupled.json")
    fig, axs = plt.subplots(1, 6, figsize=(30, 5))
    for k, h in enumerate(HN):
        axs[0].plot(out["prep|" + h]["t_prep"], out["prep|" + h]["clear"], "o-", color="C%d" % k, label=LBL[h])
    axs[0].set_xlabel("время на глубине до рывка, с"); axs[0].set_ylabel("зазор, м"); axs[0].legend(fontsize=7)
    axs[0].axhline(0, color="k", lw=.5); axs[0].set_title("O₂-запасы → анаэробный долг → прыжок")
    for k, name in enumerate(cfgs):
        a = axs[k + 1]; P = out["grid|" + name]; Z = np.array(P["clear"])
        lim = max(1.0, np.abs(Z).max())
        cs = a.contourf(P["gam1"], P["runup"], Z, levels=np.linspace(-lim, lim, 21), cmap="RdBu")
        a.contour(P["gam1"], P["runup"], Z, levels=[0], colors="k")
        a.plot(P["best"]["gam1"], P["best"]["runup"], "k*", ms=14)
        plt.colorbar(cs, ax=a); a.set_xlabel("угол разгона γ₁, °"); a.set_ylabel("длина разгона, м")
        a.set_title(LBL.get(name, name), fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_physio_coupled.png"), dpi=100); plt.close(fig)
    return out


if __name__ == "__main__":
    from common3 import load
    if "skip_req" not in sys.argv:
        part_cap()
        req = part_required()
    # profiles and the coupled study use the humpback-calibrated work capacity for every hypothesis
    # (the k_W needed for full clearance does not exist below 40 for any hypothesis: see physio_required.json)
    kc = load("validation3.json")["calibration"]["k_W_set1"]
    kW_ref = {h: kc for h in HN}
    profiles(kW_ref)
    part_coupled(kW_ref)
    print("done", time.time() - T0)
