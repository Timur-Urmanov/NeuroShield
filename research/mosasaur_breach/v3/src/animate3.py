"""Phase III animations (results/anim/v3_*.mp4, gif fallback)."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate, unpack_record, HYPOTHESES
from common3 import BASE2, OPT2, ANIM, DAT

COLS = ["#222222", "#c0392b", "#27ae60", "#8e44ad"]


def render(name, title, runs, fps=25, tspan=5.0):
    fig, ax = plt.subplots(figsize=(10.5, 6.4)); ax.set_aspect("equal")
    data = []
    for lab, an, r in runs:
        D = unpack_record(an, r["R"]); data.append((lab, an, D, r["t_head_exit"], r))
    t0 = min(d[3] for d in data if np.isfinite(d[3])) - 1.2
    ts = np.arange(t0, t0 + tspan, 1.0 / fps)
    lab0, an0, D0, te0, _ = data[0]
    xc = D0["pts"][np.searchsorted(D0["t"], te0), 0, 0]
    ax.set_xlim(xc - 16, xc + 22); ax.set_ylim(-14, 16)
    ax.axhspan(-30, 0, color="#3a7bd5", alpha=0.18); ax.axhline(0, color="#1f4e99", lw=1.5)
    arts = []
    for k, (lab, an, D, te, r) in enumerate(data):
        ln, = ax.plot([], [], "-", lw=5, color=COLS[k], solid_capstyle="round", label=lab)
        gas, = ax.plot([], [], "-", lw=9, color="#f1c40f", alpha=0.6 if an.V_g0 > 0 else 0)
        tr, = ax.plot([], [], ":", lw=1, color=COLS[k])
        arts.append((ln, gas, tr))
    txt = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", fontsize=8, family="monospace")
    ax.set_title(title, fontsize=10); ax.legend(loc="lower left", fontsize=8); ax.set_xlabel("x, м"); ax.set_ylabel("z, м")

    def upd(i):
        t = ts[i]; s = []
        for k, (lab, an, D, te, r) in enumerate(data):
            j = min(np.searchsorted(D["t"], t), len(D["t"]) - 1)
            p = D["pts"][j]
            arts[k][0].set_data(p[:, 0], p[:, 1]); arts[k][2].set_data(D["pts"][:j, 0, 0], D["pts"][:j, 0, 1])
            if an.V_g0 > 0:     # lung region along the polyline
                s_ = np.linspace(an.p["x_lung"][0], an.p["x_lung"][1], 8) * an.L
                cum = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
                arts[k][1].set_data(np.interp(s_, cum, p[:, 0]), np.interp(s_, cum, p[:, 1]))
            extra = f" газ={D['Vgas'][j]*1e3:4.0f} л" if an.V_g0 > 0 else ""
            if an.p["physiology"]: extra += f" анаэроб={100*D['E_an'][j]/an.E_an0:3.0f}%"
            s.append(f"{lab[:26]:26s} v={D['U'][j]:5.1f} тяга={D['T'][j]/1e3:5.1f}кН над водой={100*D['frac_out'][j]:3.0f}%{extra}")
        txt.set_text(f"t = {t - t0 - 1.2:+.2f} с от выхода головы\n" + "\n".join(s))
        return []

    anim = FuncAnimation(fig, upd, frames=len(ts), blit=False)
    path = os.path.join(ANIM, name + ".mp4")
    try:
        anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=1800))
    except Exception:
        path = os.path.join(ANIM, name + ".gif"); anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig); print("saved", path, flush=True)


def run(lab, akw, ctrl, runup=80.0):
    an = Animal(**akw); r = simulate(an, ctrl, runup=runup, dt=2.5e-4, rec_every=40)
    return (f"{lab}: {r['max_clear']:+.2f} м", an, r)


if __name__ == "__main__":
    only = sys.argv[1:]
    S = {}
    S["v3_v2_vs_v3"] = ("Оптимум v2: физика v2 → + контур → + лёгкие", [
        run("v2", BASE2, OPT2), run("+контур", dict(BASE2, contour=True), OPT2),
        run("+контур+лёгкие", dict(BASE2, contour=True, lungs=True), OPT2)])
    S["v3_lungs_vertical"] = ("Вертикаль: без газа / 70 мл/кг / 140 мл/кг (жёлтым — лёгкие)", [
        run("без газа", dict(BASE2, contour=True, lungs=True, fill=0.0), dict(gam1=90)),
        run("70 мл/кг", dict(BASE2, contour=True, lungs=True), dict(gam1=90)),
        run("140 мл/кг", dict(BASE2, contour=True, lungs=True, TLC=0.14), dict(gam1=90))])
    S["v3_roll"] = ("Оптимум v2 с креном 0° и 90° перед выходом (контур)", [
        run("крен 0°", dict(BASE2, contour=True, roll_model=True), OPT2),
        run("крен 90°", dict(BASE2, contour=True, roll_model=True), dict(OPT2, roll=90, roll_depth=8, roll_rate=60))])
    try:
        req = json.load(open(os.path.join(DAT, "physio_required.json")))
        kA = req["A_ectotherm|оптимум v2|clear"]["k_W"] or 40.0; kD = req["D_endotherm|оптимум v2|clear"]["k_W"] or 40.0
    except Exception:
        kA, kD = 20.0, 8.0
    bio = dict(BASE2, contour=True, lungs=True, physiology=True)
    S["v3_physiology"] = ("Мышца по модели рабочей петли (k_W=1) и с k_W, нужным для полного выхода", [
        run("D 36°C, k_W=1", dict(bio, phys=dict(HYPOTHESES["D_endotherm"], k_W=1.0)), OPT2),
        run("D 36°C, k_W=%.1f" % kD, dict(bio, phys=dict(HYPOTHESES["D_endotherm"], k_W=kD)), OPT2),
        run("A 22°C, k_W=%.1f" % kA, dict(bio, phys=dict(HYPOTHESES["A_ectotherm"], k_W=kA)), OPT2)])
    for name, (title, runs) in S.items():
        if only and name not in only: continue
        render(name, title, runs)
