"""Fast V3 smoke test (< 1-2 min): v2 regression, energy ledger with gas and fin lift, contour geometry,
gas-volume law, muscle model sanity.  Exit code 1 on failure."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from flex3 import Animal, simulate, unpack_record, NW, gas_volume_ratio, muscle_pcap, PHYS_DEFAULT, P0, RHO, G
from common3 import BASE2

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok: fails.append(name)


# 1. all switches off reproduces v2 (reference values from v2 results)
r = simulate(Animal(**BASE2), dict(gam1=90), runup=40.0, dt=2.5e-4)
try:
    import flex as F2
    r2 = F2.simulate(F2.Animal(**BASE2), dict(gam1=90), runup=40.0, dt=2.5e-4)
    check("v2 regression (bit-identical)", r["max_clear"] == r2["max_clear"], "%.6f %.6f" % (r["max_clear"], r2["max_clear"]))
except ImportError:
    check("v2 regression", abs(r["max_clear"] + 1.17) < 0.2, "%.4f" % r["max_clear"])

# 2. energy ledger: lungs (adiabatic, stiff chest) + caudal-fin lift + contour + physiology
an = Animal(**dict(BASE2, lungs=True, n_poly=1.4, K_cw=3e4, contour=True, fin_lift=True, fin_orient="horizontal",
                   physiology=True))
r = simulate(an, dict(gam1=60), runup=20.0, dt=2.5e-4, rec_every=8)
D = unpack_record(an, r["R"])
E = D["KEb"] + D["KEf"] + D["PEg"] + D["PEb"] + D["PEgas"] + D["PEel"]
W = D["W_thrust"] + D["W_drag"] + D["W_flip"] + D["W_act"] + D["W_passdamp"] + D["W_am"]
res = np.abs((E - E[0]) - W).max(); scale = max(np.abs(W).max(), 1.0)
check("energy ledger with gas/fin/physiology", res / scale < 1e-4, "rel %.2e" % (res / scale))

# 3. gas law: isothermal compliant chest at 10 m halves the volume (P doubles)
s10 = gas_volume_ratio(np.array([P0 / (RHO * G)]), 1.0, 0.0, 0.05)[0]
check("Boyle at one atmosphere of depth", abs(s10 - 0.5) < 1e-3, "%.4f" % s10)

# 4. contour criterion: horizontal animal 5 m above the water, clearance limited by the ventral fin lobe
an = Animal(**dict(BASE2, contour=True, NL=1))
y0 = np.zeros(6 + NW); y0[1] = 5.0
r = simulate(an, dict(gam1=0, attitude_on=0), y0=y0, gravity_on=0, hydro_on=0, thrust_on=0, dt=2.5e-4, tmax=0.01, rec_every=1)
D = unpack_record(an, r["R"])
exp = 5.0 - an.p["fin_lobe_v"] * an.p["fin_span"] * np.cos(np.radians(an.p["fin_sweep"]))
check("contour (fin lobe)", abs(D["clear"][0] - exp) < 1e-9, "%.4f vs %.4f" % (D["clear"][0], exp))

# 5. muscle model: Dipsosaurus-like power at 42 C and 70 g is O(100-200) W/kg
ph = dict(PHYS_DEFAULT, T_m=42.0, Tref=40.0, vmax=16.4, tau_act=0.0054, eps_pp=0.129)
p = muscle_pcap(np.linspace(0.5, 40, 400), ph).max()
check("muscle model magnitude", 80 < p < 250, "%.0f W/kg" % p)

print("ALL PASSED" if not fails else "FAILED: %s" % fails)
sys.exit(1 if fails else 0)
