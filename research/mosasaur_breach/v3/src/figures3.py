"""V1 / V2 / V3 comparison figure and summary table (figs/v3_comparison.png, data/comparison.json)."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import Animal, simulate, HYPOTHESES
from common3 import BASE2, OPT2, FIG, DAT, save, load, pmap, ROOT

V1 = json.load(open(os.path.join(ROOT, "..", "baseline_v1", "results.json")))["базовый"]["runs"]


def reopt(name):
    try:
        d = load("reopt3_%s.json" % name); return d["result"]["max_clear"], d["result"]["v_head_exit"]
    except Exception:
        return np.nan, np.nan


def froude_plot():
    """re-draw the Froude figure from data/froude3.json (grouped families, readable limits)."""
    d = load("froude3.json")
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.5))
    a = axs[0]
    fam = {"форма": "C0", "ρ=": "C1", "лёгкие": "C2", "смещение": "C3", "гибкость": "C4", "плавник": "C5", "L=": "C6", "угол": "C7"}
    for key, c in fam.items():
        rows = [r for r in d["passive"] if r.get("Fr") and r["name"].startswith(key)]
        a.scatter([r["Fr_theory"] for r in rows], [r["Fr"] for r in rows], c=c, s=30, label=key.rstrip("=:"))
    nd = [r for r in d["passive_nodrag"] if r.get("Fr")]
    a.scatter([r["Fr_theory"] for r in nd], [r["Fr"] for r in nd], c="k", marker="s", s=50, label="без сопротивления")
    for r in nd + [r for r in d["passive"] if r["name"].startswith("форма") or r["name"].startswith("L=")]:
        if r.get("Fr"): a.annotate(r["name"].replace("форма: ", "").replace("без сопротивления: ", "∅ "), (r["Fr_theory"], r["Fr"]), fontsize=7)
    lim = [0.98, 1.32]; a.plot(lim, lim, "k--", lw=.8); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("теория Fr* = √(2(1 + c/L − ξ_B/σ))"); a.set_ylabel("Fr* модели (пассивный вертикальный выход)")
    a.legend(fontsize=7); a.set_title("Порог полного выхода: семейство кривых, а не константа")
    a = axs[1]
    for L in sorted(set(r["L"] for r in d["active"])):
        rows = [r for r in d["active"] if r["L"] == L]
        a.plot([r["Pi"] for r in rows], [r["Fr_exit"] for r in rows], "o-", label="L=%g м" % L)
    a.set_xlabel("Π_P = P / (M g √(gL))"); a.set_ylabel("Fr выхода"); a.legend(); a.grid(alpha=.3)
    a.set_title("активный вертикальный разгон: подобие по Π_P (±5 %)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_froude.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    froude_plot()
    kc = load("validation3.json")["calibration"]["k_W_set1"]
    L = dict(BASE2, lungs=True, contour=True, roll_model=True)
    rows = []
    rows.append(("V1: жёсткий стержень", V1["90"]["max_clear"], max(r["max_clear"] for r in V1.values()), "лучший постоянный угол"))
    jobs = [(BASE2, dict(gam1=90), 80.0, dict(dt=2.5e-4)), (BASE2, OPT2, 80.0, dict(dt=2.5e-4)),
            (dict(BASE2, contour=True), dict(gam1=90), 80.0, dict(dt=2.5e-4)), (dict(BASE2, contour=True), OPT2, 80.0, dict(dt=2.5e-4)),
            (L, dict(gam1=90), 80.0, dict(dt=2.5e-4)), (L, OPT2, 80.0, dict(dt=2.5e-4))]
    for h in ["A_ectotherm", "D_endotherm"]:
        P = dict(L, physiology=True, phys=dict(HYPOTHESES[h], k_W=kc))
        jobs += [(P, dict(gam1=90), 80.0, dict(dt=2.5e-4)), (P, OPT2, 80.0, dict(dt=2.5e-4))]
    rr = pmap(jobs)
    c = [r["max_clear"] for r in rr]
    rows.append(("V2: многозвенное тело, 120 Вт/кг", c[0], c[1], "оптимум v2"))
    rows.append(("V3: + контур (плавник, ласты)", c[2], max(c[3], reopt("contour_P120")[0]), "переоптимизация"))
    rows.append(("V3: + лёгкие (70 мл/кг)", c[4], max(c[5], reopt("lungs_P120")[0]), "переоптимизация"))
    rows.append(("V3: + физиология A (22 °C), k_W калибр.", c[6], max(c[7], reopt("phys_A")[0]), "переоптимизация"))
    rows.append(("V3: + физиология D (36 °C), k_W калибр.", c[8], max(c[9], reopt("phys_D")[0]), "переоптимизация"))
    out = [dict(model=r[0], vertical=float(r[1]), best=float(r[2]), best_note=r[3]) for r in rows]
    save(out, "comparison.json")
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[1] for r in rows], 0.4, label="вертикальный разгон", color="C0")
    ax.bar(x + 0.2, [r[2] for r in rows], 0.4, label="лучшая найденная стратегия", color="C1")
    for i, r in enumerate(rows):
        ax.text(i - 0.2, r[1] - 0.25 if r[1] < 0 else r[1] + 0.05, "%+.2f" % r[1], ha="center", fontsize=8)
        ax.text(i + 0.2, r[2] - 0.25 if r[2] < 0 else r[2] + 0.05, "%+.2f" % r[2], ha="center", fontsize=8)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=14, fontsize=8, ha="right")
    ax.set_ylabel("зазор (строгий критерий своей версии), м"); ax.legend()
    ax.set_title("Мозазавр 13 м / 8 т: V1 → V2 → V3 (механизмы добавляются по одному)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_comparison.png"), dpi=110); plt.close(fig)
    for r in out: print(r)
