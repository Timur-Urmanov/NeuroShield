"""Animations of the most interesting scenarios (mp4 via ffmpeg + gif fallback)."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.collections import LineCollection
from common import BASE, OPT, animal, ANIM
from flex import simulate, unpack_record, classify, REGIMES

SCEN = [
    ("base_vertical_flex", "Базовый мозазавр, вертикаль (гибкое тело)", BASE, dict(gam1=90)),
    ("base_best_flex", "Базовый, 40° + ласты после выхода головы", BASE, dict(gam1=40, flip_after_exit=1, gam_post=0)),
    ("base_45_rigid_vs_flex", None, None, None),
    ("optimum_flex_vs_rigid", None, None, None),
    ("optimistic_vertical", "Оптимистичный сценарий, вертикаль", OPT, dict(gam1=90)),
]


def body_lines(an, pts):
    """thick-line segments of the body for drawing (width from the profile)."""
    return pts


def render(name, title, runs, fps=25, tspan=4.5):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_aspect("equal")
    data = []
    for lab, an, r in runs:
        D = unpack_record(an, r["R"])
        te = r["t_head_exit"]
        data.append((lab, an, D, te, r))
    t0 = min(d[3] for d in data) - 1.0
    ts = np.arange(t0, t0 + tspan, 1.0 / fps)
    lab0, an0, D0, te0, _ = data[0]
    j0 = np.searchsorted(D0["t"], te0)
    xc = D0["pts"][j0, 0, 0]                        # snout x at head exit
    ax.set_xlim(xc - 16, xc + 22); ax.set_ylim(-14, 16)
    ax.axhspan(-30, 0, color="#3a7bd5", alpha=0.18); ax.axhline(0, color="#1f4e99", lw=1.5)
    cols = ["#222222", "#c0392b", "#27ae60"]
    lines = []
    for k, (lab, an, D, te, r) in enumerate(data):
        ln, = ax.plot([], [], "-", lw=5, color=cols[k], solid_capstyle="round", label=lab)
        jt, = ax.plot([], [], "o", ms=3, color="w")
        tr, = ax.plot([], [], ":", lw=1, color=cols[k])
        lines.append((ln, jt, tr))
    txt = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", fontsize=9, family="monospace")
    ax.set_title(title or name, fontsize=11); ax.legend(loc="lower left", fontsize=8)
    ax.set_xlabel("x, м"); ax.set_ylabel("z, м")

    def upd(i):
        t = ts[i]; s = []
        for k, (lab, an, D, te, r) in enumerate(data):
            j = min(np.searchsorted(D["t"], t), len(D["t"]) - 1)
            p = D["pts"][j]
            lines[k][0].set_data(p[:, 0], p[:, 1]); lines[k][1].set_data(p[:, 0], p[:, 1])
            lines[k][2].set_data(D["pts"][:j, 0, 0], D["pts"][:j, 0, 1])
            s.append(f"{lab[:28]:28s} v={D['U'][j]:5.1f} м/с  тяга={D['T'][j]/1e3:5.1f} кН  "
                     f"над водой={100*D['frac_out'][j]:4.0f}%")
        txt.set_text(f"t = {t - t0 - 1.0:+.2f} с от выхода головы\n" + "\n".join(s))
        return []

    anim = FuncAnimation(fig, upd, frames=len(ts), blit=False)
    path = os.path.join(ANIM, name + ".mp4")
    try:
        anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=1800))
    except Exception:
        path = os.path.join(ANIM, name + ".gif"); anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    only = sys.argv[1:]
    for name, title, akw, ctrl in SCEN:
        if only and name not in only:
            continue
        if name == "base_45_rigid_vs_flex":
            runs = []
            for lab, kw in [("жёсткое тело", dict(BASE, NL=1)), ("гибкое тело (8 звеньев)", BASE)]:
                an = animal(**kw); r = simulate(an, dict(gam1=45), runup=80.0, dt=2.5e-4, rec_every=40)
                runs.append((lab, an, r))
            render(name, "45°: жёсткое vs гибкое тело (базовый сценарий)", runs)
            continue
        if name == "optimum_flex_vs_rigid":
            import json
            from common import DAT
            opt = {k: float(v) for k, v in json.load(open(os.path.join(DAT, "strategies.json")))["optimum_flex"]["ctrl"].items()}
            runs = []
            cl = []
            for lab, kw in [("жёсткое", dict(BASE, NL=1)), ("гибкое", BASE)]:
                an = animal(**kw); r = simulate(an, opt, runup=80.0, dt=2.5e-4, rec_every=40)
                runs.append((lab, an, r)); cl.append(f"{lab} {r['max_clear']:+.2f} м")
            render(name, "Оптимум DE (41°, подъём носа ластами, прогиб); макс. зазор: " + ", ".join(cl), runs)
            continue
        an = animal(**akw); r = simulate(an, ctrl, runup=80.0, dt=2.5e-4, rec_every=40)
        render(name, title + f"  →  {REGIMES[classify(r, an.L)]}", [(title.split(',')[0], an, r)])
