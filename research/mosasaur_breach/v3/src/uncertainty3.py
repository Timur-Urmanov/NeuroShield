"""Phase III §8: categorised, correlated uncertainty and control strategies A/B/C.
Mosasaur with all V3 mechanisms (lungs, contour, physiology, roll available to strategies).
Categories: fossil reconstruction, physiology, hydrodynamic coefficients, numerics (strategy handled separately).
Correlations through a Gaussian copula (see CORR).  The muscle work multiplier k_W is the humpback-calibrated value
(validation3.json) times a lognormal transfer factor (whale -> reptile: unknown, sd 0.35 in log).
Strategies: A = best of the candidate set per sample (an oracle optimiser)
            B = one fixed strategy for every sample (the best on the nominal animal, and the most robust one)
            C = adaptive rule using only what the animal can sense (run-up speed it reaches, its own buoyancy)
Outputs data/uncertainty3.json, figs/v3_uncertainty.png
"""
import os, sys, time, json
import numpy as np
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, approach_1d
from common3 import BASE2, OPT2, FIG, DAT, save, pmap, load

T0 = time.time()
N = int(os.environ.get("UQ_N", 160))
try:
    KW0 = load("validation3.json")["calibration"]["k_W_set1"]
except Exception:
    KW0 = 8.0

# name: (category, distribution, a, b)   uniform(a,b) or lognormal(median a, log-sd b) or choice
PAR = {
    "L":         ("реконструкция", "u", 11.0, 17.0),
    "bulk":      ("реконструкция", "ln", 1.0, 0.15),   # mass = 8000 (L/13)^3 * bulk
    "fin_span":  ("реконструкция", "u", 1.5, 2.6),
    "flex":      ("реконструкция", "u", 0.25, 0.8),
    "S_fore":    ("реконструкция", "u", 0.7, 1.4),
    "fin_lobe_v": ("реконструкция", "u", 0.45, 0.65),
    "T_m":       ("физиология", "u", 22.0, 36.0),
    "VO2max":    ("физиология", "ln", 8.0, 0.6),
    "k_W":       ("физиология", "ln", KW0, 0.35),
    "e_an":      ("физиология", "u", 4000.0, 9000.0),
    "TLC":       ("физиология", "u", 0.040, 0.110),
    "fill":      ("физиология", "u", 0.6, 1.0),
    "f_bone":    ("физиология", "u", 0.08, 0.16),
    "f_fat":     ("физиология", "u", 0.02, 0.12),
    "k_swim":    ("гидродинамика", "u", 1.2, 2.0),
    "eta_3d":    ("гидродинамика", "u", 0.75, 0.9),
    "CL_stall":  ("гидродинамика", "u", 1.2, 1.8),
    "CLmax_fl":  ("гидродинамика", "u", 0.6, 1.0),
    "num":       ("численные", "c", 0, 3),            # 0: NL8 dt2.5e-4, 1: NL8 dt1.25e-4, 2: NL12 dt2.5e-4
}
NAMES = list(PAR)
CORR = {("L", "bulk"): -0.3, ("T_m", "VO2max"): 0.8, ("TLC", "f_bone"): -0.5, ("T_m", "e_an"): 0.3,
        ("fin_span", "L"): 0.4}
NOM = dict(L=13.0, bulk=1.0, fin_span=2.0, flex=0.5, S_fore=1.0, fin_lobe_v=0.55, T_m=32.0, VO2max=12.0, k_W=KW0,
           e_an=6000.0, TLC=0.070, fill=1.0, f_bone=0.12, f_fat=0.05, k_swim=1.5, eta_3d=0.85, CL_stall=1.5,
           CLmax_fl=0.8, num=0)

STRATS = {
    "вертикально": (dict(gam1=90), 80.0),
    "45°": (dict(gam1=45), 80.0),
    "40°+ласты": (dict(gam1=40, flip_after_exit=1, gam_post=0), 80.0),
    "60°+ласты": (dict(gam1=60, flip_after_exit=1, gam_post=40), 80.0),
    "оптимум v2": (OPT2, 80.0),
    "оптимум v2, разгон 50": (OPT2, 50.0),
    "оптимум v2, разгон 120": (OPT2, 120.0),
    "оптимум v2 + крен 90°": (dict(OPT2, roll=90, roll_depth=8, roll_rate=60), 80.0),
}
SN = list(STRATS)


def sample(n, seed=1, vary=None):
    rng = np.random.default_rng(seed)
    k = len(NAMES)
    C = np.eye(k)
    for (a, b), r in CORR.items():
        i, j = NAMES.index(a), NAMES.index(b); C[i, j] = C[j, i] = r
    Z = rng.multivariate_normal(np.zeros(k), C, size=n); U = norm.cdf(Z)
    out = []
    for u in U:
        s = {}
        for i, nm in enumerate(NAMES):
            cat, d, a, b = PAR[nm]
            if vary is not None and cat not in vary:
                s[nm] = NOM[nm]; continue
            if d == "u": s[nm] = a + (b - a) * u[i]
            elif d == "ln": s[nm] = a * np.exp(b * norm.ppf(u[i]))
            else: s[nm] = int(min(b - 1, np.floor(u[i] * (b - a)) + a))
        out.append(s)
    return out


def animal_kw(s):
    L = s["L"]; M = 8000.0 * (L / 13) ** 3 * s["bulk"]
    NL, dt = [(8, 2.5e-4), (8, 1.25e-4), (12, 2.5e-4)][s["num"]]
    akw = dict(BASE2, L=L, mass=M, fin_span=s["fin_span"], fin_chord=0.4 * s["fin_span"], heave=0.65 * s["fin_span"],
               flex=s["flex"], S_fore=s["S_fore"], S_hind=0.6 * s["S_fore"], fin_lobe_v=s["fin_lobe_v"],
               fin_lobe_d=1.0 - s["fin_lobe_v"], k_swim=s["k_swim"], eta_3d=s["eta_3d"], CL_stall=s["CL_stall"],
               CLmax_fl=s["CLmax_fl"], TLC=s["TLC"], fill=s["fill"], f_bone=s["f_bone"], f_fat=s["f_fat"],
               lungs=True, contour=True, physiology=True, roll_model=True, NL=NL, f_max=(L / 13) ** -0.87,
               phys=dict(T_m=s["T_m"], VO2max=s["VO2max"], k_W=s["k_W"], e_an=s["e_an"], MR_dive=1.0))
    return akw, dt


def jobs_for(samples, strats):
    J = []
    for s in samples:
        akw, dt = animal_kw(s)
        for sn in strats:
            ctrl, ru = STRATS[sn]
            J.append((akw, ctrl, ru * s["L"] / 13.0, dict(dt=dt * min(1, s["L"] / 13))))
    return J


def observables(s):
    """what the animal can sense: the speed it reaches after a standard 40 m vertical run-up, its buoyancy."""
    akw, _ = animal_kw(s)
    an = Animal(**akw)
    v, *_ = approach_1d(an, np.radians(90), 40.0, 2.0)
    return dict(v40=float(v), rho=float(an.rho_mean))


if __name__ == "__main__":
    OUT = dict(N=N, k_W0=KW0, params={k: list(v) for k, v in PAR.items()}, corr={"%s|%s" % k: v for k, v in CORR.items()})
    S = sample(N)
    res = pmap(jobs_for(S, SN))
    clear = np.array([r["max_clear"] for r in res]).reshape(N, len(SN))
    frac = np.array([r["max_frac_out"] for r in res]).reshape(N, len(SN))
    Ls = np.array([s["L"] for s in S])
    print("main done", time.time() - T0, flush=True)
    crit = lambda c, f, L: dict(head=float(np.mean(f > 0)), gt40=float(np.mean(f > 0.4)), gt80=float(np.mean(f > 0.8)),
                                full=float(np.mean(c > 0)), margin=float(np.mean(c > 0.1 * L)),
                                p10=float(np.percentile(c, 10)), median=float(np.median(c)))
    OUT["strategy_B"] = {sn: crit(clear[:, j], frac[:, j], Ls) for j, sn in enumerate(SN)}
    best = clear.argmax(1)
    OUT["strategy_A"] = crit(clear[np.arange(N), best], frac[np.arange(N), best], Ls)
    OUT["strategy_A_choice"] = {sn: int((best == j).sum()) for j, sn in enumerate(SN)}
    # nominal-optimal fixed strategy
    nomres = pmap(jobs_for([NOM], SN))
    OUT["nominal"] = {sn: r["max_clear"] for sn, r in zip(SN, nomres)}
    # C: adaptive rule from observables -- fitted on the first half, tested on the second half
    obs = [observables(s) for s in S]
    v40 = np.array([o["v40"] for o in obs]); rho = np.array([o["rho"] for o in obs])
    half = N // 2
    best_rule = None
    for qv in np.percentile(v40[:half], [20, 35, 50, 65, 80]):
        for j1 in range(len(SN)):
            for j2 in range(len(SN)):
                ch = np.where(v40[:half] < qv, j1, j2)
                score = np.mean(clear[np.arange(half), ch] > 0)
                if best_rule is None or score > best_rule[0]: best_rule = (score, qv, j1, j2)
    _, qv, j1, j2 = best_rule
    ch = np.where(v40[half:] < qv, j1, j2)
    idx = np.arange(half, N)
    OUT["strategy_C"] = dict(rule=f"если скорость после 40 м вертикального разгона < {qv:.2f} м/с: «{SN[j1]}», иначе «{SN[j2]}»",
                             train_full=float(best_rule[0]), **crit(clear[idx, ch], frac[idx, ch], Ls[idx]))
    OUT["strategy_B_test_half"] = {sn: crit(clear[idx, j], frac[idx, j], Ls[idx]) for j, sn in enumerate(SN)}
    OUT["strategy_A_test_half"] = crit(clear[idx, best[idx]], frac[idx, best[idx]], Ls[idx])
    # rank correlations (what drives the outcome) for the most robust fixed strategy
    jb = int(np.argmax([OUT["strategy_B"][sn]["full"] + 1e-3 * OUT["strategy_B"][sn]["p10"] for sn in SN]))
    OUT["robust_fixed"] = SN[jb]
    from scipy.stats import spearmanr
    OUT["spearman"] = {nm: float(spearmanr([s[nm] for s in S], clear[:, jb])[0]) for nm in NAMES}
    OUT["spearman"]["v40 (наблюдаемая)"] = float(spearmanr(v40, clear[:, jb])[0])
    # category contribution: only one category varies (best robust fixed strategy)
    cats = ["реконструкция", "физиология", "гидродинамика", "численные"]
    catres = {}
    for c in cats:
        Sc = sample(max(N // 2, 40), seed=7, vary=[c])
        rc = pmap(jobs_for(Sc, [SN[jb]]))
        cc = np.array([r["max_clear"] for r in rc])
        catres[c] = dict(sd=float(cc.std()), p_full=float(np.mean(cc > 0)), p10=float(np.percentile(cc, 10)),
                         p90=float(np.percentile(cc, 90)))
        print("cat", c, catres[c], flush=True)
    OUT["by_category"] = catres
    OUT["samples"] = [dict(s, v40=o["v40"], rho=o["rho"], clear=clear[i].tolist()) for i, (s, o) in enumerate(zip(S, obs))]
    save(OUT, "uncertainty3.json")
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(21, 6))
    a = axs[0]
    keys = ["head", "gt40", "gt80", "full", "margin"]; lab = ["голова", ">40%", ">80%", "полный", "≥0.1L"]
    x = np.arange(len(keys)); w = 0.8 / (len(SN) + 2)
    for j, sn in enumerate(SN):
        a.bar(x + w * j, [OUT["strategy_B"][sn][k] for k in keys], w, label="B: " + sn)
    a.bar(x + w * len(SN), [OUT["strategy_A"][k] for k in keys], w, color="k", label="A: оптимум для каждого образца")
    a.bar(x + w * (len(SN) + 1), [OUT["strategy_C"][k] for k in keys], w, color="r", label="C: адаптивное правило (тест)")
    a.set_xticks(x + 0.4); a.set_xticklabels(lab); a.set_ylabel("доля образцов параметров (НЕ вероятность поведения)")
    a.legend(fontsize=6)
    a = axs[1]
    sp = OUT["spearman"]; ks = sorted(sp, key=lambda k: -abs(sp[k]))
    a.barh(range(len(ks)), [sp[k] for k in ks], color=["C%d" % (["реконструкция", "физиология", "гидродинамика", "численные"].index(PAR[k][0]) if k in PAR else 4) for k in ks])
    a.set_yticks(range(len(ks))); a.set_yticklabels(ks, fontsize=7); a.invert_yaxis()
    a.set_xlabel("ранговая корреляция с зазором (%s)" % SN[jb])
    a = axs[2]
    a.bar(range(len(cats)), [catres[c]["sd"] for c in cats], color=["C0", "C1", "C2", "C3"])
    a.set_xticks(range(len(cats))); a.set_xticklabels(cats); a.set_ylabel("СКО зазора, м (варьирует одна категория)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_uncertainty.png"), dpi=110); plt.close(fig)
    print("done", time.time() - T0)
