"""Phase III §2: comparative anatomy.
 (a) hydrodynamic similarity vs anatomy: same mass/length, body shape of each group alone (shape only),
     then the group's anatomical package (spine range, flippers, fin)                     -> data/anatomy_groups.json
 (b) dorso-ventral bend actually USED by the successful manoeuvres vs the anatomically assumed range
 (c) anisotropic spine + roll: converting lateral flexibility into a vertical manoeuvre    -> data/anatomy_roll.json
 (d) hypocercal thrust-line tilt beta (rotates with roll)
Figures: figs/v3_anatomy.png
"""
import os, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate, unpack_record
from common3 import BASE2, OPT2, FIG, DAT, save, pmap

T0 = time.time()
B = dict(BASE2, contour=True)
ROLL = dict(OPT2, roll=90, roll_depth=8, roll_rate=60)
STR = {"вертикально": dict(gam1=90), "оптимум v2": OPT2, "оптимум v2 + крен 90°": ROLL}

# anatomical packages (ASSUMPTIONS, see BIOLOGY.md table): dorso-ventral range flex (rad, whole body),
# lateral range flex_lat, flippers, caudal fin geometry relative to the 13 m / 8 t reference
GROUPS = {
    "мозазавр": dict(profile="mosasaur", flex=0.5, flex_lat=1.2, S_fore=1.0, S_hind=0.6, fin_span=2.0),
    "ихтиозавр (тунниформ)": dict(profile="ichthyosaur", flex=0.25, flex_lat=0.5, S_fore=1.2, S_hind=0.4, fin_span=2.8),
    "китообразное": dict(profile="whale", flex=1.5, flex_lat=0.4, S_fore=1.0, S_hind=0.0, fin_span=2.6),
    "варан / крокодил (без хвостового плавника)": dict(profile="mosasaur", flex=0.3, flex_lat=1.6, S_fore=0.3, S_hind=0.3,
                                                         fin_span=1.0),
    "морская змея": dict(profile="snake", flex=0.6, flex_lat=2.5, S_fore=0.0, S_hind=0.0, fin_span=1.2),
    "акула (контроль)": dict(profile="shark", flex=0.3, flex_lat=0.8, S_fore=1.0, S_hind=0.0, fin_span=2.4),
}


def bend_used(akw, ctrl):
    an = Animal(**akw)
    r = simulate(an, ctrl, runup=80.0, dt=2.5e-4, rec_every=4)
    D = unpack_record(an, r["R"])
    pts = D["pts"]; seg = np.diff(pts, axis=1)
    th = np.unwrap(np.arctan2(seg[:, :, 1], seg[:, :, 0]), axis=0)
    total = np.abs(np.diff(th, axis=1)).sum(1)          # sum of |relative joint angles|
    net = np.abs(th[:, 0] - th[:, -1])
    sub = D["t"] <= (r["t_maxclear"] if np.isfinite(r["t_maxclear"]) else D["t"][-1])
    return dict(clear=float(r["max_clear"]), total_bend_max_deg=float(np.degrees(total[sub].max())),
                net_bend_max_deg=float(np.degrees(net[sub].max())), range_deg=float(np.degrees(akw.get("flex", 0.5))))


if __name__ == "__main__":
    OUT = {}
    # (a) groups: shape only, then full package
    jobs, meta = [], []
    for g, pk in GROUPS.items():
        for mode in ["только форма", "форма + анатомия"]:
            akw = dict(B, profile=pk["profile"]) if mode == "только форма" else dict(B, **pk, fin_chord=0.4 * pk["fin_span"],
                                                                                    heave=0.65 * pk["fin_span"])
            if mode != "только форма" and pk["S_fore"] == 0: akw["S_fore"] = 1e-6
            for sn, c in STR.items():
                jobs.append((dict(akw, roll_model=True), c, 80.0, dict(dt=2.5e-4))); meta.append((g, mode, sn))
    rr = pmap(jobs)
    grp = {}
    for (g, mode, sn), r in zip(meta, rr):
        grp.setdefault(g, {}).setdefault(mode, {})[sn] = dict(clear=r["max_clear"], v=r["v_head_exit"], frac=r["max_frac_out"])
    OUT["groups"] = grp
    print("groups", time.time() - T0, flush=True)
    # (b) bend used
    OUT["bend_used"] = {"оптимум v2, Φ=0.5": bend_used(B, OPT2), "оптимум v2, Φ=0.26": bend_used(dict(B, flex=0.26), OPT2),
                        "вертикально, Φ=0.5": bend_used(B, dict(gam1=90))}
    print("bend", OUT["bend_used"], flush=True)
    # (c) roll x dorso-ventral range (lateral range fixed 1.2 rad), (d) beta x roll
    flexes = [0.15, 0.25, 0.5, 0.8]; rolls = [0, 30, 60, 90]
    jobs = [(dict(B, roll_model=True, flex=f), dict(OPT2, roll=ro, roll_depth=8, roll_rate=60), 80.0, dict(dt=2.5e-4))
            for f in flexes for ro in rolls]
    # same, but contour criterion off (to separate geometry of the rolled contour from dynamics)
    jobs2 = [(dict(BASE2, roll_model=True, flex=f), dict(OPT2, roll=ro, roll_depth=8, roll_rate=60), 80.0, dict(dt=2.5e-4))
             for f in flexes for ro in rolls]
    betas = [-0.15, 0.0, 0.15]
    jobs3 = [(dict(B, roll_model=True, beta_fin=b), dict(OPT2, roll=ro, roll_depth=8, roll_rate=60), 80.0, dict(dt=2.5e-4))
             for b in betas for ro in rolls]
    r1 = pmap(jobs); r2 = pmap(jobs2); r3 = pmap(jobs3)
    OUT["roll"] = dict(flex=flexes, roll=rolls,
                       clear=np.array([r["max_clear"] for r in r1]).reshape(4, 4).tolist(),
                       clear_centreline=np.array([r["max_clear"] for r in r2]).reshape(4, 4).tolist(),
                       clear_v2crit=np.array([r["max_clear_v2crit"] for r in r1]).reshape(4, 4).tolist(),
                       v=np.array([r["v_head_exit"] for r in r1]).reshape(4, 4).tolist())
    OUT["beta"] = dict(beta=betas, roll=rolls, clear=np.array([r["max_clear"] for r in r3]).reshape(3, 4).tolist())
    save(OUT, "anatomy.json")
    fig, axs = plt.subplots(1, 3, figsize=(21, 6))
    a = axs[0]
    gs = list(GROUPS); x = np.arange(len(gs))
    for j, (mode, sn, c) in enumerate([("только форма", "оптимум v2", "C0"), ("форма + анатомия", "оптимум v2", "C1"),
                                       ("форма + анатомия", "оптимум v2 + крен 90°", "C2"),
                                       ("форма + анатомия", "вертикально", "C3")]):
        a.bar(x + 0.2 * (j - 1.5), [grp[g][mode][sn]["clear"] for g in gs], 0.2, color=c, label=f"{mode}, {sn}")
    a.set_xticks(x); a.set_xticklabels(gs, rotation=15, fontsize=7); a.axhline(0, color="k", lw=.5)
    a.set_ylabel("зазор, м (13 м, 8 т, 120 Вт/кг)"); a.legend(fontsize=7); a.set_title("гидродинамическое сходство ≠ анатомия")
    a = axs[1]
    for i, f in enumerate(flexes):
        a.plot(rolls, OUT["roll"]["clear"][i], "o-", color="C%d" % i, label="Φ_дв=%.2f рад, контур" % f)
        a.plot(rolls, OUT["roll"]["clear_centreline"][i], ":", color="C%d" % i)
    a.set_xlabel("крен перед выходом, °"); a.set_ylabel("зазор, м"); a.axhline(0, color="k", lw=.5)
    a.set_title("крен переводит боковую гибкость в вертикальную\n(пунктир: критерий по оси тела)"); a.legend(fontsize=7)
    a = axs[2]
    for i, b in enumerate(betas):
        a.plot(rolls, OUT["beta"]["clear"][i], "o-", label="β=%.2f рад" % b)
    a.set_xlabel("крен, °"); a.set_ylabel("зазор, м"); a.legend(); a.set_title("наклон линии тяги гипоцеркального плавника")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_anatomy.png"), dpi=110); plt.close(fig)
    print("done", time.time() - T0)
