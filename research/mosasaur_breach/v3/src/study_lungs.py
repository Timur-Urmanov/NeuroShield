"""Phase III §1: lungs, variable buoyancy, density sensitivity.
Outputs results/data/lungs_*.json, figs/v3_lung_*.png, figs/v3_density_*.png
"""
import os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from flex3 import Animal, simulate, unpack_record, approach_1d, NW, RHO, G, net_buoyancy
from common3 import BASE2, OPT2, FIG, DAT, save, pmap, evaluate

T0 = time.time()
LUNG = dict(BASE2, lungs=True, contour=True, roll_model=True)   # roll_model with roll=0 == no roll (verified)
S45 = dict(gam1=45)
STRAT = {"вертикально": dict(gam1=90), "45°": S45, "оптимум v2": OPT2,
         "оптимум v2 + крен 90°": dict(OPT2, roll=90, roll_depth=8, roll_rate=60)}


# =============================================================== A. density cliff diagnosis (v2 physics)
def hybrid(job):
    """approach with density rho_a, final 2L with density rho_b (v2 physics)."""
    rho_a, rho_b, ctrl, dt = job
    an_a = Animal(**dict(BASE2, rho_b=rho_a)); an_b = Animal(**dict(BASE2, rho_b=rho_b))
    gam = np.radians(ctrl["gam1"]); sd = 2.0 * an_b.L; pre = 80.0 - sd
    v, *_ = approach_1d(an_a, gam, pre, 2.0)
    n = an_b.NL + 2
    y0 = np.zeros(2 * n + NW); y0[0] = -sd * np.cos(gam); y0[1] = -sd * np.sin(gam); y0[2:n] = gam
    y0[n] = v * np.cos(gam); y0[n + 1] = v * np.sin(gam)
    r = simulate(an_b, ctrl, y0=y0, dt=dt)
    return dict(rho_a=rho_a, rho_b=rho_b, clear=float(r["max_clear"]), v=float(r["v_head_exit"]),
                pitch=float(r["pitch_exit"]), frac=float(r["max_frac_out"]), t_exit=float(r["t_head_exit"]))


def part_A():
    rhos = np.round(np.arange(1010, 1040.01, 1.0), 2)
    jobs = []
    for cname, ctrl in [("45", S45), ("opt", OPT2)]:
        for dt in [2.5e-4, 1.25e-4]:
            for rp in [0.3, 0.0]:
                for rb in rhos:
                    jobs.append((dict(BASE2, rho_b=float(rb), ripple=rp), ctrl, 80.0, dict(dt=dt), (cname, dt, rp)))
    res = pmap([j[:4] for j in jobs])
    A = {}
    for j, r in zip(jobs, res):
        key = "%s|dt=%g|ripple=%g" % j[4]
        A.setdefault(key, []).append(dict(rho=j[0]["rho_b"], clear=r["max_clear"], v=r["v_head_exit"],
                                          pitch=r["pitch_exit"], frac=r["max_frac_out"], t_exit=r["t_head_exit"]))
    # fine scan around the cliff for 45 deg
    fine = np.round(np.arange(1018, 1031.01, 0.25), 2)
    resf = pmap([(dict(BASE2, rho_b=float(rb)), S45, 80.0, dict(dt=2.5e-4)) for rb in fine])
    A["fine45"] = [dict(rho=float(rb), clear=r["max_clear"], v=r["v_head_exit"], pitch=r["pitch_exit"],
                        frac=r["max_frac_out"], t_exit=r["t_head_exit"]) for rb, r in zip(fine, resf)]
    # split: density only in the approach vs only in the final phase
    from multiprocessing import Pool
    with Pool(4) as pool:
        A["only_approach"] = pool.map(hybrid, [(float(rb), 1026.0, S45, 2.5e-4) for rb in rhos])
        A["only_final"] = pool.map(hybrid, [(1026.0, float(rb), S45, 2.5e-4) for rb in rhos])
    # passive-exit theory: same exit state, gravity/buoyancy only after exit -> clearance vs rho at fixed v, pitch
    save(A, "lungs_density_diag.json")
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    for key, c in [("45|dt=0.00025|ripple=0.3", "C0"), ("45|dt=0.000125|ripple=0.3", "C1"),
                   ("45|dt=0.00025|ripple=0", "C2"), ("opt|dt=0.00025|ripple=0.3", "C3"),
                   ("opt|dt=0.000125|ripple=0.3", "C4"), ("opt|dt=0.00025|ripple=0", "C5")]:
        d = A[key]; x = [e["rho"] for e in d]
        ls = "--" if "0.000125" in key else "-"
        for ax, q in zip(axs[0], ["clear", "pitch", "v"]):
            ax.plot(x, [e[q] for e in d], ls, color=c, marker=".", label=key)
    d = A["fine45"]; x = [e["rho"] for e in d]
    for ax, q in zip(axs[1], ["clear", "pitch", "t_exit"]):
        ax.plot(x, [e[q] for e in d], "k.-", label="45°, шаг 0.25")
    for key, c in [("only_approach", "m"), ("only_final", "g")]:
        d = A[key]
        for ax, q in zip(axs[1], ["clear", "pitch"]):
            ax.plot([e["rho_a"] if key == "only_approach" else e["rho_b"] for e in d], [e[q] for e in d], "o-",
                    color=c, ms=3, label="плотность меняется только " + ("на разгоне" if key == "only_approach" else "в финале 2L"))
    for ax, t in zip(axs.flat, ["зазор, м", "тангаж при выходе, °", "скорость выхода, м/с", "зазор, м (тонкий шаг)",
                                "тангаж при выходе, °", "время выхода головы, с"]):
        ax.set_xlabel("плотность тела, кг/м³"); ax.set_ylabel(t); ax.grid(alpha=.3); ax.legend(fontsize=6)
    axs[0, 0].axhline(0, color="k", lw=.5); axs[1, 0].axhline(0, color="k", lw=.5)
    fig.suptitle("Диагностика «обрыва» по плотности (физика v2: без лёгких, без контура)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_density_diag.png"), dpi=110); plt.close(fig)
    return A


# =============================================================== B. buoyancy regimes, traces
def part_B():
    cases = {"без воздуха (fill 0)": dict(fill=0.0),
             "нейтрален у поверхности (70 мл/кг)": dict(fill=1.0),
             "нейтрален на 10 м (140 мл/кг)": dict(fill=1.0, TLC=0.140),
             "положителен после вдоха (110 мл/кг)": dict(fill=1.0, TLC=0.110),
             "жёсткая грудь K=2e5 Па, 70 мл/кг": dict(fill=1.0, K_cw=2e5),
             "адиабата n=1.4, 70 мл/кг": dict(fill=1.0, n_poly=1.4)}
    out = {}
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    for k, (name, kw) in enumerate(cases.items()):
        an = Animal(**dict(LUNG, **kw))
        dd = np.linspace(0, 60, 241)
        nb = np.array([net_buoyancy(an, x) for x in dd])
        r = simulate(an, OPT2, runup=80.0, dt=2.5e-4, rec_every=8)
        D = unpack_record(an, r["R"])
        zneu = dd[np.argmin(np.abs(nb))] if nb.min() < 0 < nb.max() else (0.0 if nb[0] < 0 else np.inf)
        out[name] = dict(rho_mean=an.rho_mean, Vgas0_L=an.V_g0 * 1e3, neutral_depth=float(zneu),
                         net_buoy_kN={str(x): float(net_buoyancy(an, x) / 1e3) for x in [0, 5, 10, 30, 60]},
                         x_cb=an.xcb, x_cg=an.xcg, clear=float(r["max_clear"]), v=float(r["v_head_exit"]),
                         pitch=float(r["pitch_exit"]), frac=float(r["max_frac_out"]),
                         W_gas_J=float(D["W_gas"][-1]))
        c = "C%d" % k
        axs[0, 0].plot(nb / 1e3, -dd, color=c, label=name)
        axs[0, 1].plot(D["t"], D["Vgas"] * 1e3, color=c)
        axs[0, 2].plot(D["t"], D["Fbuoy"] / 1e3, color=c)
        axs[1, 0].plot(D["t"], D["U"], color=c)
        axs[1, 1].plot(D["t"], D["pts"][:, 0, 1], color=c)
        axs[1, 2].plot(D["t"], D["clear"], color=c)
        print("B", name, out[name], flush=True)
    for ax, (xl, yl) in zip(axs.flat, [("чистая плавучесть, кН", "глубина, м"), ("t, с", "объём газа, л"),
                                       ("t, с", "архимедова сила минус вес, кН"), ("t, с", "скорость, м/с"),
                                       ("t, с", "высота головы, м"), ("t, с", "зазор контура, м")]):
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.3)
    axs[0, 0].axvline(0, color="k", lw=.5); axs[0, 0].legend(fontsize=7)
    fig.suptitle("Режимы плавучести (стратегия «оптимум v2», лёгкие + контур)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_lung_regimes.png"), dpi=110); plt.close(fig)
    save(out, "lungs_regimes.json")
    return out


# =============================================================== C. phase diagrams
def grid(name, xs, ys, mk, xl, yl, ctrl_of=None):
    jobs = []
    for y in ys:
        for x in xs:
            akw, ctrl, runup = mk(x, y)
            jobs.append((akw, ctrl, runup, dict(dt=2.5e-4)))
    res = pmap(jobs)
    Z = np.array([r["max_clear"] for r in res]).reshape(len(ys), len(xs))
    F = np.array([r["max_frac_out"] for r in res]).reshape(len(ys), len(xs))
    V = np.array([r["v_head_exit"] for r in res]).reshape(len(ys), len(xs))
    out = dict(x=list(map(float, xs)), y=list(map(float, ys)), clear=Z.tolist(), frac=F.tolist(), v=V.tolist(),
               xlabel=xl, ylabel=yl)
    save(out, "lungs_phase_%s.json" % name)
    print("C", name, "done", time.time() - T0, flush=True)
    return out


def draw_phase(ax, P, title):
    X, Y = np.meshgrid(P["x"], P["y"]); Z = np.array(P["clear"])
    lim = max(2.0, np.nanmax(np.abs(Z)))
    cs = ax.contourf(X, Y, Z, levels=np.linspace(-lim, lim, 21), cmap="RdBu")
    ax.contour(X, Y, Z, levels=[0], colors="k", linewidths=2)
    ax.contour(X, Y, np.array(P["frac"]), levels=[0.4, 0.8], colors=["0.4", "0.2"], linestyles=":")
    plt.colorbar(cs, ax=ax, label="зазор контура, м")
    ax.set_xlabel(P["xlabel"]); ax.set_ylabel(P["ylabel"]); ax.set_title(title, fontsize=10)


def part_C():
    lv = np.linspace(0, 120, 9)          # lung volume mL/kg (TLC*fill)
    g = np.radians(OPT2["gam1"])
    P1 = grid("volume_x_depth", lv, np.linspace(5, 50, 10),
              lambda x, y: (dict(LUNG, TLC=max(x, 1e-6) / 1000, fill=1.0 if x > 0 else 0.0), OPT2, y / np.sin(g)),
              "объём лёгких, мл/кг", "глубина начала разгона, м")
    P2 = grid("volume_x_power", lv, np.linspace(60, 220, 9),
              lambda x, y: (dict(LUNG, TLC=max(x, 1e-6) / 1000, fill=1.0 if x > 0 else 0.0, P_spec=y), OPT2, 80.0),
              "объём лёгких, мл/кг", "удельная мощность, Вт/кг мышц")
    # chest compliance x initial (surface) density: density controlled by inhaled fraction of a 110 mL/kg TLC
    P3 = grid("compliance_x_density", np.array([0, 1e4, 3e4, 1e5, 3e5, 1e6]), np.linspace(0.0, 1.0, 9),
              lambda x, y: (dict(LUNG, K_cw=x, TLC=0.110, fill=y), OPT2, 80.0),
              "жёсткость грудной клетки K, Па (0 = податливая)", "заполнение лёгких (TLC 110 мл/кг)")
    P3["y_density"] = [float(Animal(**dict(LUNG, TLC=0.110, fill=f)).rho_mean) for f in P3["y"]]
    save(P3, "lungs_phase_compliance_x_density.json")
    centres = np.linspace(0.15, 0.65, 11)
    out4 = {}
    for sname, ctrl in STRAT.items():
        res = pmap([(dict(LUNG, x_lung=(c - 0.11, c + 0.11)), ctrl, 80.0, dict(dt=2.5e-4)) for c in centres])
        res_e = pmap([(dict(LUNG, x_lung=(c - 0.11, c + 0.11), e_lung=0.0), ctrl, 80.0, dict(dt=2.5e-4)) for c in centres])
        out4[sname] = dict(x=list(map(float, centres)), clear=[r["max_clear"] for r in res],
                           clear_e0=[r["max_clear"] for r in res_e], pitch=[r["pitch_exit"] for r in res],
                           frac=[r["max_frac_out"] for r in res])
    out4["x_cg"] = Animal(**LUNG).xcg / 13.0
    save(out4, "lungs_phase_centre_x_strategy.json")
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    draw_phase(axs[0, 0], P1, "объём лёгких × глубина начала разгона")
    draw_phase(axs[0, 1], P2, "объём лёгких × мышечная мощность")
    draw_phase(axs[1, 0], P3, "жёсткость грудной клетки × заполнение")
    axs[1, 0].set_xscale("symlog", linthresh=1e4)
    a2 = axs[1, 0].twinx(); a2.set_ylim(axs[1, 0].get_ylim())
    a2.set_yticks(P3["y"][::2]); a2.set_yticklabels(["%.0f" % d for d in P3["y_density"][::2]]); a2.set_ylabel("ρ у поверхности")
    a = axs[1, 1]
    for k, sname in enumerate(STRAT):
        a.plot(out4[sname]["x"], out4[sname]["clear"], "o-", color="C%d" % k, label=sname)
        a.plot(out4[sname]["x"], out4[sname]["clear_e0"], ":", color="C%d" % k)
    a.axvline(out4["x_cg"], color="k", ls="--", lw=.8, label="центр масс")
    a.axhline(0, color="k", lw=.5)
    a.set_xlabel("центр газа, доля L от морды"); a.set_ylabel("зазор, м"); a.legend(fontsize=8)
    a.set_title("положение центра газа × стратегия (пунктир: газ на оси тела)", fontsize=10)
    fig.suptitle("Фазовые диаграммы лёгких (V3: лёгкие + контур; физиология выключена; P=120 Вт/кг если не варьируется)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_lung_phase.png"), dpi=110); plt.close(fig)
    return P1, P2, P3, out4


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    if "A" in parts: part_A(); print("A done", time.time() - T0, flush=True)
    if "B" in parts: part_B(); print("B done", time.time() - T0, flush=True)
    if "C" in parts: part_C(); print("C done", time.time() - T0, flush=True)
