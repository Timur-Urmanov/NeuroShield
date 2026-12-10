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


if __name__ == "__main__":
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
