"""Verification of the 2D discrete-vortex fin model.
A. convergence in number of bound vortices N and time step (steps per cycle)
B. agreement with Garrick (1936) linear theory as a function of k and amplitude:
   determines where the earlier '2 %' agreement is valid.
C. core-radius sensitivity.
"""
import numpy as np, json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from dvm import flap, garrick_plunge

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
res = {}

# ---------- A. convergence ----------
cases = {
    "linear plunge k=0.5 h/c=0.05": dict(k=0.5, h_c=0.05, theta0=0.0),
    "mosasaur St=0.26 (k=0.25, h/c=1.63, th0=19deg)": dict(k=0.25, h_c=1.625, theta0=np.radians(19.1)),
    "mosasaur St=0.52 (k=0.5, h/c=1.63, th0=38deg)": dict(k=0.5, h_c=1.625, theta0=np.radians(38.4)),
}
conv = {}
for name, c in cases.items():
    rows = []
    for N in [8, 16, 24, 48]:
        for spc in [40, 80, 160, 320]:
            if N == 48 and spc < 160: continue
            r = flap(c["k"], c["h_c"], c["theta0"], N=N, spc=spc, cycles=5)
            rows.append(dict(N=N, spc=spc, CT=float(r["CT"]), CP=float(r["CP"]), eta=float(r["eta"])))
            print(name, N, spc, f"CT={r['CT']:.4f} eta={r['eta']:.4f}", flush=True)
    conv[name] = rows
res["convergence"] = conv

# ---------- C. vortex core ----------
core = []
for d in [0.005, 0.01, 0.03, 0.06, 0.1]:
    r = flap(0.25, 1.625, np.radians(19.1), delta=d, cycles=5)
    core.append(dict(delta=d, CT=float(r["CT"]), eta=float(r["eta"])))
res["core"] = core
print("core", core)

# ---------- B. Garrick map ----------
ks = [0.1, 0.2, 0.5, 1.0, 2.0]
hcs = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5]
eCT = np.zeros((len(hcs), len(ks))); eeta = np.zeros_like(eCT)
for i, hc in enumerate(hcs):
    for j, k in enumerate(ks):
        r = flap(k, hc, 0.0, cycles=6, spc=120, N=24)
        g = garrick_plunge(k, 2 * hc)
        eCT[i, j] = 100 * (r["CT"] / g[0] - 1); eeta[i, j] = 100 * (r["eta"] / g[2] - 1)
        print(f"hc={hc} k={k} dCT={eCT[i,j]:+.1f}% deta={eeta[i,j]:+.1f}%", flush=True)
res["garrick_map"] = dict(k=ks, h_c=hcs, err_CT_pct=eCT.tolist(), err_eta_pct=eeta.tolist())
json.dump(res, open(os.path.join(OUT, "data", "verify_dvm.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for a, E, ttl in [(ax[0], eCT, "ошибка C_T vs Гаррик, %"), (ax[1], eeta, "ошибка η vs Гаррик, %")]:
    im = a.imshow(E, origin="lower", cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    a.set_xticks(range(len(ks))); a.set_xticklabels(ks); a.set_yticks(range(len(hcs))); a.set_yticklabels(hcs)
    a.set_xlabel("приведённая частота k = ωb/U"); a.set_ylabel("амплитуда h0/c")
    for i in range(len(hcs)):
        for j in range(len(ks)):
            a.text(j, i, f"{E[i,j]:+.0f}", ha="center", va="center", fontsize=8)
    a.set_title(ttl); plt.colorbar(im, ax=a)
for name, rows in conv.items():
    for N in [8, 16, 24, 48]:
        rr = [r for r in rows if r["N"] == N]
        ref = rows[-1]["CT"]
        ax[2].plot([r["spc"] for r in rr], [100 * (r["CT"] / ref - 1) for r in rr], "o-",
                   label=f"{name.split('(')[0]} N={N}", alpha=.8)
ax[2].set_xscale("log"); ax[2].set_xlabel("шагов на период"); ax[2].set_ylabel("C_T отн. N=48, 320 шаг., %")
ax[2].legend(fontsize=6); ax[2].set_title("Сходимость вихревого метода"); ax[2].axhline(0, c="k", lw=.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs", "v1_dvm_verification.png"), dpi=120)
