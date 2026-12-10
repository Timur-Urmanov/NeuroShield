"""All summary figures from results/data/*.json (+ a few dedicated runs for trajectories and energy phases)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from common import BASE, OPT, CONS, animal, DAT, FIG, scaled
from flex import simulate, unpack_record, approach_1d, REGIMES, classify, RHO, G

RCOL = ["#d9d9d9", "#9ecae1", "#4292c6", "#fd8d3c", "#d94801"]
RCMAP = ListedColormap(RCOL); RNORM = BoundaryNorm(np.arange(-0.5, 5.5, 1), 5)
J = lambda n: json.load(open(os.path.join(DAT, n)))
BEST = dict(gam1=40, flip_after_exit=1, gam_post=0)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=120); plt.close(fig); print("fig", name)


def regime_legend(ax):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(RCOL, REGIMES)], fontsize=7, loc="lower right")


# ------------------------------------------------------------------ rigid vs flexible + baseline v1
def fig_rigid_flex():
    S = J("strategies.json")["families"]
    base_v1 = json.load(open(os.path.join(DAT, "..", "..", "baseline_v1", "results.json")))["базовый"]["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for tag, col in [("flex", "#c0392b"), ("rigid", "#2c3e50")]:
        rows = S[tag]["2 постоянный угол"]["rows"]
        a = [r["ctrl"]["gam1"] for r in rows]; c = [r["max_clear"] for r in rows]
        ax[0].plot(a, c, "o-", color=col, label=f"v2 {'гибкое (8 звеньев)' if tag=='flex' else 'жёсткое'}: постоянный угол")
        rows = S[tag]["5 ласты после выхода головы"]["rows"]
        best = {}
        for r in rows:
            g = r["ctrl"]["gam1"]; best[g] = max(best.get(g, -99), r["max_clear"])
        ax[0].plot(list(best), list(best.values()), "s--", color=col, alpha=.7, label=f"v2 {tag}: + ласты после выхода (лучший gam_post)")
    a = sorted(int(k) for k in base_v1); c = [base_v1[str(k)]["max_clear"] for k in a]
    ax[0].plot(a, c, "^:", color="#7f8c8d", label="v1 (baseline), критерий по оси тела, без присоед. массы")
    ax[0].axhline(0, color="k", lw=.8); ax[0].set_xlabel("угол разгона, °"); ax[0].set_ylabel("макс. зазор нижней точки тела, м")
    ax[0].legend(fontsize=7); ax[0].set_title("Жёсткая vs гибкая модель (базовый мозазавр, 13 м, 8 т, 120 Вт/кг)")
    # family bars
    fams = [k for k in S["flex"]]
    xs = np.arange(len(fams))
    fb = [S["flex"][k]["best"]["max_clear"] for k in fams]
    rb = [S["rigid"][k]["best"]["max_clear"] if k in S["rigid"] else np.nan for k in fams]
    ax[1].bar(xs - 0.2, rb, 0.4, color="#2c3e50", label="жёсткое тело")
    ax[1].bar(xs + 0.2, fb, 0.4, color="#c0392b", label="гибкое тело")
    st = J("strategies.json")
    if "optimum_flex" in st:
        ax[1].bar(len(fams) + 0.2, st["optimum_flex"]["result"]["max_clear"], 0.4, color="#e67e22", label="оптимизация (DE), гибкое")
        ax[1].bar(len(fams) - 0.2, st["optimum_on_rigid"]["max_clear"], 0.4, color="#7f8c8d", label="те же управления, жёсткое")
        fams = fams + ["7 комбинированная (оптимум)"]
    ax[1].set_xticks(range(len(fams))); ax[1].set_xticklabels([f.split(" ", 1)[1][:28] for f in fams], rotation=30, ha="right", fontsize=8)
    ax[1].axhline(0, color="k", lw=.8); ax[1].set_ylabel("лучший зазор в семействе, м"); ax[1].legend(fontsize=7)
    ax[1].set_title("Лучший результат по семействам стратегий")
    save(fig, "f3_rigid_vs_flex_strategies.png")


# ------------------------------------------------------------------ trajectories + deformation decomposition
def fig_traj():
    opt = {k: float(v) for k, v in J("strategies.json")["optimum_flex"]["ctrl"].items()}
    cases = [("Вертикаль, гибкое", BASE, dict(gam1=90)),
             ("40° + ласты (лучшая простая), гибкое", BASE, BEST),
             ("Оптимум DE: 41° + подъём носа ластами\nс глубины 6 м + прогиб, гибкое", BASE, opt),
             ("тот же оптимум, ЖЁСТКОЕ тело", dict(BASE, NL=1), opt),
             ("Оптимистичный, вертикаль", OPT, dict(gam1=90))]
    fig, axs = plt.subplots(2, 5, figsize=(25, 9), gridspec_kw=dict(height_ratios=[1.4, 1]))
    for k, (tt, akw, ctrl) in enumerate(cases):
        an = animal(**akw); r = simulate(an, ctrl, runup=80, dt=2.5e-4, rec_every=40)
        D = unpack_record(an, r["R"]); te = r["t_head_exit"]
        a = axs[0, k]
        sel = np.where((D["t"] > te - 0.8) & (D["t"] < te + 2.6))[0][::3]
        for i, j in enumerate(sel):
            a.plot(D["pts"][j, :, 0], D["pts"][j, :, 1], "-", lw=2.5, color=plt.cm.viridis(i / max(len(sel) - 1, 1)))
        a.axhline(0, color="#1f4e99"); a.axhspan(-30, 0, color="#3a7bd5", alpha=.12)
        a.set_ylim(-14, 16); a.set_xlim(-20, 26); a.set_aspect("equal", adjustable="box")
        a.set_title(f"{tt}\n{REGIMES[classify(r, an.L)]}, зазор {r['max_clear']:+.2f} м", fontsize=9)
        # deformation: commanded (active) vs actual
        b = axs[1, k]
        pts = D["pts"]
        th = np.arctan2(pts[:, :-1, 1] - pts[:, 1:, 1], pts[:, :-1, 0] - pts[:, 1:, 0])
        phi = np.degrees(np.diff(np.unwrap(th, axis=1), axis=1))
        m = (D["t"] > te - 0.8) & (D["t"] < te + 2.6)
        tot = phi.sum(1)
        b.plot(D["t"][m] - te, tot[m], "k", lw=2, label="суммарный изгиб тела Σφ")
        for jj in range(phi.shape[1]):
            b.plot(D["t"][m] - te, phi[m, jj], lw=.8, alpha=.7)
        b.axvline(0, color="#1f4e99", ls=":")
        b.set_xlabel("t − t(выход головы), с"); b.set_ylabel("углы в суставах, °")
        b.set_title(f"допустимо Σφ_max = {np.degrees(an.phi_max.sum()):.0f}°; CL ласт (макс) = {np.abs(D['CL'][m]).max():.2f}", fontsize=8)
        b.legend(fontsize=7)
    save(fig, "f4_trajectories_deformation.png")


def fig_active_passive():
    """split deformation into active (commanded by muscles) and passive (external loads)."""
    an = animal(**BASE)
    ctrl = dict(gam1=35, curv_amp=1.0, curv_mode=0, curv_t0=0.0)
    ra = simulate(an, ctrl, runup=80, dt=2.5e-4, rec_every=20)           # muscles active
    rp = simulate(an, dict(ctrl, passive=1), runup=80, dt=2.5e-4, rec_every=20)   # vertical-plane muscles relaxed
    rs = simulate(an, dict(gam1=35), runup=80, dt=2.5e-4, rec_every=20)  # active, straight command
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for r, lab, col in [(rs, "активно: команда «прямо» (отклонение = пассивное)", "#2c3e50"),
                        (ra, "активно: команда «прогиб» при выходе", "#c0392b"),
                        (rp, "мышцы в вертикальной плоскости расслаблены (чисто пассивно)", "#27ae60")]:
        D = unpack_record(an, r["R"]); te = r["t_head_exit"]
        pts = D["pts"]; th = np.arctan2(pts[:, :-1, 1] - pts[:, 1:, 1], pts[:, :-1, 0] - pts[:, 1:, 0])
        tot = np.degrees(np.diff(np.unwrap(th, axis=1), axis=1)).sum(1)
        m = (D["t"] > te - 1) & (D["t"] < te + 2.5)
        ax[0].plot(D["t"][m] - te, tot[m], color=col, label=lab)
        ax[1].plot(D["t"][m] - te, D["W_act"][m] / 1e3 - D["W_act"][m][0] / 1e3, color=col)
        ax[2].plot(D["t"][m] - te, D["zmin"][m], color=col, label=f"макс. зазор {r['max_clear']:+.2f} м")
    ax[0].set_ylabel("суммарный изгиб Σφ, °"); ax[0].legend(fontsize=7); ax[0].set_title("Активная vs пассивная деформация (35°)")
    ax[1].set_ylabel("работа мышц изгиба, кДж"); ax[1].set_title("Энергия на изгиб")
    ax[2].set_ylabel("низшая точка оси тела, м"); ax[2].axhline(0, color="k", lw=.6); ax[2].legend(fontsize=7)
    for a in ax: a.set_xlabel("t − t(выход головы), с"); a.axvline(0, color="#1f4e99", ls=":")
    save(fig, "f4b_active_vs_passive.png")


# ------------------------------------------------------------------ energy by phases
def fig_energy():
    cases = [("вертикаль", BASE, dict(gam1=90)), ("40°+ласты", BASE, BEST), ("оптим., вертикаль", OPT, dict(gam1=90))]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for a, (tt, akw, ctrl) in zip(axs, cases):
        an = animal(**akw)
        r = simulate(an, ctrl, runup=80, dt=2.5e-4, rec_every=8)
        D = unpack_record(an, r["R"]); te = r["t_head_exit"]; tm = r["t_maxclear"]
        idx = [0, np.searchsorted(D["t"], te), np.searchsorted(D["t"], tm), len(D["t"]) - 1]
        names = ["подход (≤2L)", "выход: голова→макс.\nзазор", "после макс. зазора"]
        keys = [("E_muscle", "мышцы (мех.)"), ("W_thrust", "полезная тяга"), ("W_drag", "сопротивление"),
                ("W_flip", "ласты"), ("W_am", "сброс присоед. массы"), ("W_act", "изгиб (мышцы)")]
        E = D["KEb"] + D["KEf"]; P = D["PEg"] + D["PEb"] + D["PEel"]
        width = 0.11; xs = np.arange(3)
        for k, (key, lab) in enumerate(keys):
            vals = [(D[key][idx[i + 1]] - D[key][idx[i]]) / 1e3 for i in range(3)]
            a.bar(xs + (k - 3) * width, vals, width, label=lab)
        a.bar(xs + 3 * width, [(E[idx[i + 1]] - E[idx[i]]) / 1e3 for i in range(3)], width, color="k", label="Δ кинетич. (тело+вода)")
        a.bar(xs + 4 * width, [(P[idx[i + 1]] - P[idx[i]]) / 1e3 for i in range(3)], width, color="#7f8c8d", label="Δ потенц. (g, Архимед, упр.)")
        a.set_xticks(xs); a.set_xticklabels(names, fontsize=8); a.axhline(0, color="k", lw=.6)
        a.set_ylabel("кДж"); a.set_title(f"{tt}: мышцы на разгоне (1D) {r['E_muscle_runup']/1e6:.2f} МДж\n"
                                         f"всего до макс. зазора {r['E_at_maxclear']/1e6:.2f} МДж", fontsize=9)
    axs[0].legend(fontsize=7)
    save(fig, "f5_energy_phases.png")


# ------------------------------------------------------------------ phase diagrams
def imshow_regime(ax, G_, xk, yk, title, xlab, ylab, logy=False):
    xs = G_["axes"][xk]; ys = G_["axes"][yk]
    Z = np.full((len(ys), len(xs)), np.nan); C = np.full_like(Z, np.nan)
    for r in G_["rows"]:
        i = ys.index(r[yk]); j = xs.index(r[xk])
        Z[i, j] = r.get("regime", np.nan); C[i, j] = r.get("max_clear", np.nan)
    ax.imshow(Z, origin="lower", cmap=RCMAP, norm=RNORM, aspect="auto")
    cs = ax.contour(np.arange(len(xs)), np.arange(len(ys)), C, levels=[0.0], colors="k", linewidths=2)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x:g}" for x in xs], fontsize=7)
    ax.set_yticks(range(len(ys))); ax.set_yticklabels([f"{y:g}" for y in ys], fontsize=7)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title, fontsize=9)
    for i in range(len(ys)):
        for j in range(len(xs)):
            if np.isfinite(C[i, j]): ax.text(j, i, f"{C[i,j]:.1f}", ha="center", va="center", fontsize=5.5)


def fig_phase():
    P = J("phase.json")
    fig, axs = plt.subplots(2, 3, figsize=(19, 10.5))
    imshow_regime(axs[0, 0], P["L_P_vertical"], "L", "P", "Длина × удельная мощность: вертикаль (разгон 6L)", "L, м", "P, Вт/кг мышц")
    imshow_regime(axs[0, 1], P["L_P_best"], "L", "P", "Длина × удельная мощность: 40° + ласты", "L, м", "P, Вт/кг мышц")
    imshow_regime(axs[0, 2], P["angle_runup"], "angle", "ru", "Угол × длина разгона (базовый)", "угол, °", "разгон / L")
    imshow_regime(axs[1, 0], P["drag_P"], "k", "P", "Сопротивление × мощность (40°+ласты)", "k_swim (×трение)", "P, Вт/кг мышц")
    imshow_regime(axs[1, 1], P["flex_P_nocurl"], "flex", "P", "Гибкость × мощность (без активного прогиба)", "Φ (рад; 0 = жёсткое тело)", "P, Вт/кг мышц")
    imshow_regime(axs[1, 2], P["flex_P"], "flex", "P", "Гибкость × мощность (+ активный прогиб)", "Φ (рад; 0 = жёсткое тело)", "P, Вт/кг мышц")
    regime_legend(axs[0, 2])
    fig.suptitle("Фазовые диаграммы режимов (цвет — режим, число — макс. зазор, м; чёрная линия — порог полного отрыва)")
    save(fig, "f6_phase_diagrams.png")


def fig_universal():
    P = J("phase.json")
    rows = [r for k in ("L_P_vertical", "L_P_best") for r in P[k]["rows"] if "Fr" in r]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for k, mk in [("L_P_vertical", "o"), ("L_P_best", "s")]:
        rr = [r for r in P[k]["rows"] if "Fr" in r]
        sc = ax[0].scatter([r["Fr"] for r in rr], [r["max_clear"] / r["L"] for r in rr], c=[r["L"] for r in rr],
                           cmap="viridis", marker=mk, s=28, label="вертикаль" if mk == "o" else "40°+ласты")
        ax[1].scatter([r["Fr_t"] for r in rr], [r["Fr"] for r in rr], c=[r["L"] for r in rr], cmap="viridis", marker=mk, s=20)
    plt.colorbar(sc, ax=ax[0], label="L, м")
    ax[0].axhline(0, color="k", lw=.7); ax[0].axhline(0.1, color="k", lw=.5, ls=":")
    ax[0].axvline(1.0, color="#c0392b", ls="--", lw=1, label="пассивный вертикальный стержень: Fr=1")
    ax[0].set_xlabel("Fr = v_выхода / √(gL)"); ax[0].set_ylabel("зазор / L"); ax[0].legend(fontsize=7)
    ax[0].set_title("Коллапс по числу Фруда (все длины 3–18 м, все мощности)")
    ff = np.linspace(0, 1.6, 10); ax[1].plot(ff, ff, "k:", lw=.8)
    ax[1].set_xlabel("Fr_t (предельная скорость на глубине, η≈0.7)"); ax[1].set_ylabel("Fr выхода"); ax[1].set_title("Скорость выхода vs предельная")
    # angle-runup grid in Fr terms
    rr = P["angle_runup"]["rows"]
    sc = ax[2].scatter([r["Fr"] for r in rr], [r["angle"] for r in rr], c=[r["regime"] for r in rr], cmap=RCMAP, norm=RNORM, s=50)
    ax[2].set_xlabel("Fr выхода"); ax[2].set_ylabel("угол разгона, °"); ax[2].set_title("Режим в координатах (Fr, угол), 13 м")
    regime_legend(ax[2])
    save(fig, "f8_universal.png")


def fig_scaling():
    S = J("scaling.json")
    fig, ax = plt.subplots(1, 4, figsize=(24, 5.2))
    D = J("density_fine.json")
    for strat, col in [("45deg", "#2980b9"), ("40deg+flippers", "#c0392b")]:
        rr = [r for r in D if r["strat"] == strat]
        ax[3].plot([r["rho"] for r in rr], [r["max_clear"] for r in rr], "o-", ms=3, color=col, label=strat)
    ax[3].axvline(1030, color="k", ls=":", lw=.8, label="базовый мозазавр (1030)")
    ax[3].axvline(RHO, color="#2471a3", ls="--", lw=.8, label="морская вода (1025)")
    ax[3].axhline(0, color="k", lw=.6); ax[3].legend(fontsize=7)
    ax[3].set_xlabel("плотность тела, кг/м³"); ax[3].set_ylabel("макс. зазор, м")
    ax[3].set_title("А, детально: крутой склон у нейтральной плавучести", fontsize=10)
    for variant, ls in [("P fixed", "-"), ("P ~ M", "--")]:
        for strat, col in [("vertical", "#2c3e50"), ("45deg", "#2980b9"), ("40deg+flippers", "#c0392b")]:
            rr = sorted([r for r in S["A"] if r["variant"] == variant and r["strat"] == strat], key=lambda r: r["rho"])
            ax[0].plot([r["rho"] / RHO for r in rr], [r["max_clear"] for r in rr], ls, color=col, label=f"{strat}, {variant}")
    ax[0].axhline(0, color="k", lw=.6); ax[0].axvline(1, color="k", lw=.4, ls=":")
    ax[0].set_xlabel("относительная плотность ρ_тела/ρ_воды"); ax[0].set_ylabel("макс. зазор, м")
    ax[0].set_title("А: масса при неизменной геометрии (13 м)"); ax[0].legend(fontsize=6)
    for k, ru in enumerate(["6L", "80 m"]):
        a = ax[1 + k]
        for variant, ls in [("Pspec const, f~L^-0.87", "-"), ("work-loop: Pspec~L^-0.87", "--"), ("Pspec const, f const", ":")]:
            for strat, col in [("vertical", "#2c3e50"), ("40deg+flippers", "#c0392b")]:
                rr = sorted([r for r in S["B"] if r["variant"] == variant and r["runup"] == ru and r["strat"] == strat and "max_clear" in r],
                            key=lambda r: r["L"])
                a.plot([r["L"] for r in rr], [r["max_clear"] / r["L"] for r in rr], ls, marker="o", ms=3, color=col,
                       label=f"{strat}; {variant}")
        a.axhline(0, color="k", lw=.6); a.axhline(0.1, color="k", lw=.4, ls=":")
        a.set_xlabel("L, м"); a.set_ylabel("зазор / L"); a.set_title(f"Б: геометрическое подобие, разгон {ru}")
        a.legend(fontsize=6)
    save(fig, "f7_scaling.png")


def fig_validation():
    V = J("validation.json")
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.2))
    names = list(V["max_effort"])
    for i, n in enumerate(names):
        r = V["max_effort"][n]
        ax[0].bar(i - 0.2, r["v_head_exit"], 0.4, color="#c0392b" if r.get("set") != "calibration" else "#7f8c8d",
                  label="модель, макс. усилие" if i == 1 else None)
        if r.get("v_obs_mean"):
            ax[0].errorbar(i + 0.2, r["v_obs_mean"], yerr=r.get("v_obs_sd") or 0, fmt="o", color="k",
                           label="наблюдения (среднее ± sd)" if i == 0 else None)
        if r.get("v_obs_max"):
            ax[0].plot(i + 0.2, r["v_obs_max"], "k^", label="наблюдаемый максимум" if i == 0 else None)
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, rotation=20)
    ax[0].set_ylabel("скорость выхода, м/с"); ax[0].legend(fontsize=7)
    ax[0].set_title(f"Калибровка: горбач (серый), P = {V['calibration']['P_spec']:.0f} Вт/кг мышц;\nостальные — независимый прогноз")
    for n, sc in V["scan"].items():
        for ang in sorted(set(r["angle"] for r in sc)):
            rr = sorted([r for r in sc if r["angle"] == ang and "v_head_exit" in r], key=lambda r: r["v_head_exit"])
            L = animal(**__import__("validation").species(n, 100.0))
            Lb = L.L
            ax[1].plot([r["v_head_exit"] / np.sqrt(G * Lb) for r in rr], [r["max_clear"] / Lb for r in rr], "o-", ms=3,
                       label=f"{n} {ang:.0f}°", alpha=.8)
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_xlabel("Fr выхода"); ax[1].set_ylabel("зазор / L")
    ax[1].set_title(f"Порог полного выхода. Горбачи: доля полных прыжков\nмодель {100*V['humpback_full_fraction_pred']:.0f}% vs наблюд. {100*V['humpback_full_fraction_obs']:.0f}%")
    ax[1].legend(fontsize=6)
    for ang in sorted(set(r["angle"] for r in V["scan"]["humpback"])):
        rr = sorted([r for r in V["scan"]["humpback"] if r["angle"] == ang], key=lambda r: r["v_head_exit"])
        ax[2].plot([r["v_head_exit"] for r in rr], [r["max_frac_out"] for r in rr], "o-", ms=3, label=f"горбач {ang:.0f}°")
    ax[2].axvspan(6.1 - 1.8, 6.1 + 1.8, color="#bbb", alpha=.35, label="наблюдаемая скорость (среднее ± sd)")
    ax[2].axhline(0.4, color="k", ls="--", lw=.8, label="40% тела над водой")
    ax[2].axhline(1.0, color="k", lw=.6)
    ax[2].set_xlabel("скорость выхода головы, м/с"); ax[2].set_ylabel("макс. доля длины тела над водой")
    ax[2].set_title("Горбач: какая доля тела выходит из воды", fontsize=10); ax[2].legend(fontsize=7)
    save(fig, "f9_validation.png")


def fig_uncertainty():
    U = J("uncertainty.json")
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    keys = list(U["priors"])
    from scipy.stats import spearmanr
    labs = {"vertical": "вертикаль", "best": "40°+ласты", "optimum": "оптимум DE"}
    cols = {"vertical": "#2c3e50", "best": "#7f8c8d", "optimum": "#c0392b"}
    pf = {}
    W = 0.27
    for n, st in enumerate(["vertical", "best", "optimum"]):
        rows = [r for r in U[st] if "max_clear" in r and np.isfinite(r["max_clear"])]
        X = np.array([[r["params"][k] for k in keys] for r in rows]); y = np.array([r["max_clear"] for r in rows])
        rho = np.array([spearmanr(X[:, i], y)[0] for i in range(len(keys))])
        if n == 0: order = np.argsort(np.abs(rho))
        ax[0].barh(np.arange(len(keys)) + (n - 1) * W, rho[order], W, color=cols[st], label=labs[st])
        pf[st] = np.mean(y > 0)
        ax[1].hist(y, bins=np.linspace(-9, 9, 55), color=cols[st], alpha=.5,
                   label=f"{labs[st]}: P(полный отрыв) = {100*pf[st]:.0f}%  (N={len(y)})")
    ax[0].set_yticks(range(len(keys))); ax[0].set_yticklabels(np.array(keys)[order])
    ax[0].axvline(0, color="k", lw=.6); ax[0].legend(fontsize=8)
    ax[0].set_xlabel("ранговая корреляция Спирмена параметра с макс. зазором")
    ax[0].set_title("Чувствительность (Монте-Карло по 12 априорным распределениям)", fontsize=10)
    ax[1].axvline(0, color="k"); ax[1].set_xlabel("макс. зазор, м"); ax[1].set_ylabel("число выборок"); ax[1].legend(fontsize=8)
    ax[1].set_title("Распределение результата по неопределённости параметров", fontsize=10)
    save(fig, "f10_uncertainty.png")


def fig_explore():
    E = J("explore_extra.json")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for body, col in [("flex", "#c0392b"), ("rigid", "#2c3e50")]:
        rr = [r for r in E["pullup_depth"] if r["body"] == body]
        ax[0].plot([r["d_switch"] for r in rr], [r["clear"] for r in rr], "o-", color=col, label="гибкое" if body == "flex" else "жёсткое")
    ax[0].axhline(0, color="k", lw=.6); ax[0].set_xlabel("глубина головы в момент команды «нос вверх», м")
    ax[0].set_ylabel("макс. зазор, м"); ax[0].legend(); ax[0].set_title("Поздний подъём носа ластами (41° разгон, 80 м)")
    for c, col in [("vertical", "#2c3e50"), ("60+flip", "#2980b9"), ("40+flip", "#27ae60"), ("optimum", "#c0392b")]:
        rr = [r for r in E["runup"] if r["ctrl"] == c]
        ax[1].plot([r["v"] for r in rr], [r["clear"] for r in rr], "o-", color=col, label=c)
        for r in rr[::3]: ax[1].annotate(f"{r['runup']:.0f} м", (r["v"], r["clear"]), fontsize=6)
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_xlabel("скорость выхода головы, м/с (меняется длиной разгона)")
    ax[1].set_ylabel("макс. зазор, м"); ax[1].legend(fontsize=8)
    ax[1].set_title("Немонотонность: «медленная плоская» ветвь (разгон 10–20 м)\nи «быстрая» ветвь")
    save(fig, "f3b_pullup_and_runup.png")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["rigid_flex", "explore", "traj", "active_passive", "energy", "phase", "universal", "scaling", "validation", "uncertainty"]
    for w in which:
        try:
            globals()["fig_" + w]()
        except Exception as e:
            print("FAILED", w, repr(e))
