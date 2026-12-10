"""Phase III §6 (Froude universality) and §7 (run-up non-monotonicity).
Outputs data/froude3.json, data/islands.json, figs/v3_froude.png, figs/v3_islands.png

§6 theory (passive vertical exit, no drag, rigid): a station at distance x from the snout is submerged while the
snout rises from 0 to x, so the buoyancy work during emergence is rho g sum(vol_i x_i) = rho g V x_B, and the
gravity work to lift the whole body by L (+ contour margin c) is M g (L + c).  Hence
     Fr*^2 = v*^2 / (g L) = 2 (1 + c/L - xi_B / sigma),   xi_B = x_B / L,  sigma = M / (rho V)
For a uniform neutral rod Fr* = 1.  Shape (xi_B), lungs (xi_B and sigma), fin lobes (c), density (sigma)
therefore shift the threshold: a FAMILY of curves, not a universal number.  Drag, added-mass loss and the
spine's elasticity add corrections that are measured here numerically.
"""
import os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate, NW, RHO, G
from common3 import BASE2, OPT2, FIG, DAT, save, pmap

T0 = time.time()


# =============================================================== §6 passive launches
def passive_clear(akw, v0, angle=90.0, crit="clear"):
    an = Animal(**akw)
    n = an.NL + 2; g = np.radians(angle)
    y0 = np.zeros(2 * n + NW); y0[0] = -0.02 * np.cos(g); y0[1] = -0.02 * np.sin(g); y0[2:n] = g
    y0[n] = v0 * np.cos(g); y0[n + 1] = v0 * np.sin(g)
    r = simulate(an, dict(gam1=angle, attitude_on=0, use_flip=0), y0=y0, thrust_on=0, dt=2.5e-4 * min(1, an.L / 13),
                 tmax=3.0 * np.sqrt(an.L / G) + 2.0)
    return r["max_clear"] if crit == "clear" else r["max_clear_v2crit"]


def theory(akw, crit="clear"):
    an = Animal(**akw)
    xB = float((an.vol * an.xs).sum() / an.vol.sum())
    sigma = an.M / (RHO * an.vol.sum())
    if crit == "clear" and akw.get("contour"):
        p = an.p
        c = max(p["fin_lobe_v"] * p["fin_span"] * np.cos(np.radians(p["fin_sweep"])), an.h.max(),
                an.h[an.s_fore] + p["fl_drop"])
    else:
        c = an.h[-1] if False else 0.0
    return dict(xi_B=xB / an.L, sigma=sigma, c_over_L=c / an.L,
                Fr_theory=float(np.sqrt(max(2 * (1 + c / an.L - xB / an.L / sigma), 0))))


def frstar(args):
    name, akw, angle, crit = args
    L = akw.get("L", 13.0)
    lo, hi = 0.2 * np.sqrt(G * L), 2.5 * np.sqrt(G * L)
    if passive_clear(akw, hi, angle, crit) < 0: return dict(name=name, Fr=None)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if passive_clear(akw, mid, angle, crit) > 0: hi = mid
        else: lo = mid
    out = dict(name=name, angle=angle, crit=crit, Fr=float(0.5 * (lo + hi) / np.sqrt(G * L)))
    out.update(theory(akw, crit))
    # no-drag / no-added-mass reference run (isolates the hydrodynamic correction)
    return out


def part_froude():
    base = dict(BASE2, S_fore=0, S_hind=0)            # passive: no flippers
    cases = []
    # geometry family (v2 physics, centreline criterion) -> pure shape effect
    for prof in ["cylinder", "mosasaur", "whale", "shark", "ichthyosaur", "snake"]:
        cases.append(("форма: " + prof, dict(base, profile=prof), 90.0, "v2"))
    # density family
    for rho in [990, 1010, 1026, 1050, 1080]:
        cases.append(("ρ=%d" % rho, dict(base, rho_b=float(rho)), 90.0, "v2"))
    # lungs: volume and position
    for tlc in [0.0, 0.035, 0.070, 0.105]:
        for xl in [(0.12, 0.34), (0.30, 0.52)]:
            cases.append(("лёгкие %d мл/кг, центр %.2f" % (tlc * 1000, np.mean(xl)),
                          dict(base, lungs=True, TLC=max(tlc, 1e-9), fill=1.0 if tlc > 0 else 0.0, x_lung=xl), 90.0, "v2"))
    # mass distribution (does not enter theory for vertical exit)
    for sk in [-0.6, 0.0, 0.6]:
        cases.append(("смещение массы %+.1f" % sk, dict(base, lungs=True, mass_skew=sk), 90.0, "v2"))
    # stiffness
    for fl in [0.0, 0.5, 1.5]:
        cases.append(("гибкость Φ=%.1f" % fl, dict(base, flex=fl, NL=8 if fl > 0 else 1), 90.0, "v2"))
    # fin area -> contour margin
    for span in [1.0, 2.0, 3.0]:
        cases.append(("плавник %.0f м, контур" % span, dict(base, fin_span=span, contour=True), 90.0, "clear"))
    # scale (Reynolds / drag)
    for L in [2.0, 6.0, 13.0, 26.0]:
        cases.append(("L=%g м" % L, dict(base, L=L, mass=8000.0 * (L / 13) ** 3, fin_span=2 * L / 13,
                                          fin_chord=0.8 * L / 13, heave=0.1 * L), 90.0, "v2"))
    # angle
    for ang in [60.0, 75.0]:
        cases.append(("угол %d°" % ang, base, ang, "v2"))
    from multiprocessing import Pool
    with Pool(4) as pool:
        res = pool.map(frstar, cases)
    for r in res: print("Fr", r, flush=True)
    # no-drag, no-added-mass check of the theory on 3 shapes
    chk = []
    for prof in ["cylinder", "mosasaur", "whale"]:
        akw = dict(base, profile=prof, k_swim=0.0, Cd_n=0.0, kappa_ax=0.0, am_scale=1e-6, CD0_fl=0.0, NL=1)
        chk.append(("без сопротивления: " + prof, akw, 90.0, "v2"))
    with Pool(3) as pool:
        res_nd = pool.map(frstar, chk)
    for r in res_nd: print("Fr nodrag", r, flush=True)
    return res, res_nd


def part_active():
    """active similarity: Fr_exit vs Pi_P = P / (M g sqrt(gL)) for isometric mosasaurs of different size."""
    out = []
    Ls = [4.0, 8.0, 13.0, 20.0]; Pis = [0.15, 0.25, 0.35, 0.5, 0.7]
    jobs = []; meta = []
    for L in Ls:
        M = 8000.0 * (L / 13) ** 3
        for Pi in Pis:
            P = Pi * M * G * np.sqrt(G * L)
            Pspec = P / (0.30 * M)
            akw = dict(BASE2, L=L, mass=M, P_spec=Pspec, fin_span=2 * L / 13, fin_chord=0.8 * L / 13, heave=1.3 * L / 13,
                       S_fore=1.0 * (L / 13) ** 2, S_hind=0.6 * (L / 13) ** 2, f_max=(L / 13) ** -0.5)
            jobs.append((akw, dict(gam1=90), 6.0 * L, dict(dt=2.5e-4 * min(1, L / 13))))
            meta.append(dict(L=L, Pi=Pi, P_spec=Pspec))
    rr = pmap(jobs)
    for m, r in zip(meta, rr):
        out.append(dict(m, Fr_exit=r["v_head_exit"] / np.sqrt(G * m["L"]), clear_over_L=r["max_clear"] / m["L"],
                        frac=r["max_frac_out"]))
    return out


# =============================================================== §7 run-up islands
def part_islands():
    C40 = dict(gam1=40, flip_after_exit=1, gam_post=0)
    C60 = dict(gam1=60, flip_after_exit=1, gam_post=40)
    rus = np.arange(8.0, 160.01, 4.0)
    variants = {
        "40+ласты": (BASE2, C40, dict(dt=2.5e-4)),
        "40+ласты, dt/2": (BASE2, C40, dict(dt=1.25e-4)),
        "40+ласты, пульсация тяги 0": (dict(BASE2, ripple=0.0), C40, dict(dt=2.5e-4)),
        "40+ласты, фаза пульсации π/2": (dict(BASE2, ripple_phase=np.pi / 2), C40, dict(dt=2.5e-4)),
        "40+ласты, фаза пульсации π": (dict(BASE2, ripple_phase=np.pi), C40, dict(dt=2.5e-4)),
        "40+ласты, NL=12": (dict(BASE2, NL=12), C40, dict(dt=2.5e-4)),
        "60+ласты": (BASE2, C60, dict(dt=2.5e-4)),
        "60+ласты, пульсация 0": (dict(BASE2, ripple=0.0), C60, dict(dt=2.5e-4)),
        "оптимум v2": (BASE2, OPT2, dict(dt=2.5e-4)),
        "оптимум v2, пульсация 0": (dict(BASE2, ripple=0.0), OPT2, dict(dt=2.5e-4)),
    }
    out = {}
    for name, (akw, ctrl, sk) in variants.items():
        rr = pmap([(akw, ctrl, float(ru), sk) for ru in rus])
        out[name] = dict(runup=rus.tolist(), clear=[r["max_clear"] for r in rr], v=[r["v_head_exit"] for r in rr],
                         pitch=[r["pitch_exit"] for r in rr], t_exit=[r["t_head_exit"] for r in rr],
                         frac=[r["max_frac_out"] for r in rr])
        print("isl", name, "done", time.time() - T0, flush=True)
    # ripple phase at head exit: thrust ripple ~ cos(4 pi f t + phase) with t from the start of the 2L model
    # local refinement around the first sign change of the baseline
    base = out["40+ласты"]; c = np.array(base["clear"])
    idx = np.where(np.diff(np.sign(c)) != 0)[0]
    if idx.size:
        r0 = rus[idx[0]]
        fine = np.arange(r0 - 6, r0 + 6.01, 0.25)
        rr = pmap([(BASE2, C40, float(ru), dict(dt=2.5e-4)) for ru in fine])
        rr2 = pmap([(BASE2, C40, float(ru), dict(dt=6.25e-5)) for ru in fine])
        out["fine"] = dict(runup=fine.tolist(), clear=[r["max_clear"] for r in rr], clear_dt4=[r["max_clear"] for r in rr2],
                           v=[r["v_head_exit"] for r in rr], pitch=[r["pitch_exit"] for r in rr])
    # initial-condition sensitivity: perturb the run-up start speed
    rr = pmap([(BASE2, C40, 60.0, dict(dt=2.5e-4, v0=v0)) for v0 in np.linspace(1.0, 3.0, 21)])
    out["v0_scan"] = dict(v0=np.linspace(1.0, 3.0, 21).tolist(), clear=[r["max_clear"] for r in rr])
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["F", "I"]
    if "F" in parts:
        res, res_nd = part_froude()
        act = part_active()
        save(dict(passive=res, passive_nodrag=res_nd, active=act), "froude3.json")
        fig, axs = plt.subplots(1, 2, figsize=(16, 6))
        a = axs[0]
        ok = [r for r in res if r.get("Fr")]
        a.scatter([r["Fr_theory"] for r in ok], [r["Fr"] for r in ok], c="C0", label="модель (сопротивление, присоед. масса, гибкость)")
        okn = [r for r in res_nd if r.get("Fr")]
        a.scatter([r["Fr_theory"] for r in okn], [r["Fr"] for r in okn], c="C3", marker="s", label="без сопротивления")
        for r in ok: a.annotate(r["name"], (r["Fr_theory"], r["Fr"]), fontsize=6)
        lim = [0.6, 1.8]; a.plot(lim, lim, "k--", lw=.8); a.plot(lim, [1.03 * x / 1.0 for x in lim], alpha=0)
        a.set_xlabel("теория Fr* = √(2(1 + c/L − ξ_B/σ))"); a.set_ylabel("Fr* модели (пассивный выход)")
        a.legend(fontsize=8); a.set_title("Порог полного выхода: семейство, а не константа")
        a = axs[1]
        for L in sorted(set(r["L"] for r in act)):
            rows = [r for r in act if r["L"] == L]
            a.plot([r["Pi"] for r in rows], [r["Fr_exit"] for r in rows], "o-", label="L=%g м" % L)
        a.set_xlabel("Π_P = P / (M g √(gL))"); a.set_ylabel("Fr выхода"); a.legend(); a.set_title("активный разгон: подобие")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_froude.png"), dpi=110); plt.close(fig)
        print("F done", time.time() - T0, flush=True)
    if "I" in parts:
        isl = part_islands()
        save(isl, "islands.json")
        fig, axs = plt.subplots(2, 2, figsize=(17, 11))
        for name, d in isl.items():
            if name in ("fine", "v0_scan"): continue
            a = axs[0, 0] if name.startswith("40") else axs[0, 1]
            a.plot(d["runup"], d["clear"], ".-", label=name)
        for a in axs[0]: a.axhline(0, color="k", lw=.5); a.legend(fontsize=7); a.set_xlabel("длина разгона, м"); a.set_ylabel("зазор, м")
        if "fine" in isl:
            f = isl["fine"]
            axs[1, 0].plot(f["runup"], f["clear"], "k.-", label="dt=2.5e-4")
            axs[1, 0].plot(f["runup"], f["clear_dt4"], "r.--", label="dt=6.25e-5")
            axs[1, 0].set_title("локальное сгущение сетки"); axs[1, 0].legend(); axs[1, 0].set_xlabel("длина разгона, м")
        axs[1, 1].plot(isl["v0_scan"]["v0"], isl["v0_scan"]["clear"], "o-")
        axs[1, 1].set_xlabel("начальная скорость разгона, м/с (разгон 60 м)"); axs[1, 1].set_ylabel("зазор, м")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_islands.png"), dpi=110); plt.close(fig)
        print("I done", time.time() - T0, flush=True)
