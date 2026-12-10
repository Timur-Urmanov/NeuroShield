"""Fast smoke test (~1-2 min incl. numba compilation): the model still satisfies its key checks.

1. analytic passive exit of a neutrally buoyant rod: s_max / L = Fr (Fr < 1), full exit for Fr > 1;
2. energy ledger of the full flexible model closes (residual << work done);
3. regression: base mosasaur, vertical, flexible model -> tail ~1.17 m under water (results/data/strategies.json).
Exit code 0 = all passed.
"""
import sys
import numpy as np
from flex import Animal, simulate, unpack_record, RHO, G, NW
from common import BASE, animal

failed = []


def check(name, ok, msg):
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {msg}", flush=True)
    if not ok:
        failed.append(name)


# 1. analytic passive exit
for Fr0 in (0.7, 1.3):
    L = 13.0
    an = Animal(NL=1, profile="cylinder", L=L, R=0.05, rho_b=RHO, k_swim=0, wave_amp=0, Cd_n=0, kappa_ax=0,
                S_fore=0, S_hind=0, CD0_fl=0, Ns=416)
    n = 3; v0 = Fr0 * np.sqrt(G * L)
    y0 = np.zeros(2 * n + NW); y0[1] = -0.2; y0[2] = np.pi / 2; y0[n + 1] = v0
    r = simulate(an, dict(attitude_on=0), y0=y0, thrust_on=0, dt=2.5e-4, tmax=8, rec_every=4)
    head = unpack_record(an, r["R"])["pts"][:, 0, 1]
    if Fr0 < 1:
        err = abs(head.max() / (Fr0 * L) - 1)
        check(f"analytic exit Fr={Fr0}", err < 0.02, f"s_max/(Fr L) - 1 = {err:.2e}")
    else:
        check(f"analytic exit Fr={Fr0}", (head - L).max() > 0, f"rod fully out (max tail height {(head - L).max():.2f} m)")

# 2. energy ledger
an = Animal(NL=8)
r = simulate(an, dict(gam1=45), dt=2.5e-4, rec_every=8)
D = unpack_record(an, r["R"])
E = D["KEb"] + D["KEf"] + D["PEg"] + D["PEb"] + D["PEel"]
W = D["W_thrust"] + D["W_drag"] + D["W_flip"] + D["W_act"] + D["W_passdamp"] + D["W_am"]
res = np.abs((E - E[0]) - W).max() / max(np.abs(D["W_thrust"]).max(), 1.0)
check("energy ledger (NL=8, 45 deg)", res < 1e-3, f"max residual / thrust work = {res:.1e}")

# 3. regression on the headline number
r = simulate(animal(**BASE), dict(gam1=90), runup=80.0, dt=2.5e-4)
check("base vertical clearance", abs(r["max_clear"] - (-1.17)) < 0.05, f"{r['max_clear']:+.3f} m (expected -1.17)")

print("ALL PASSED" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
