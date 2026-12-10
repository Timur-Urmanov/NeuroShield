"""Fit of the work-loop muscle model to the two Dipsosaurus dorsalis work-loop points
(Swoap et al. 1993, J Exp Biol; values from abstracts/snippets -- see LITERATURE_V3_raw.md):
    15 C: 20 W/kg at f_opt 3.3 Hz;  42 C: 154 W/kg at f_opt 20.1 Hz;  vmax(40 C) 16.4 L0/s (fast fibres).
Free parameters: strain eps_pp, activation/relaxation time tau(40 C), Q10 of tau, Q10 of vmax, shape factor k_shape.
sigma0 = 250 kPa and Q10_sigma = 1.2 are fixed (literature ranges).  Output: data/muscle_fit.json
The fitted kinetics are then scaled to body mass with tau ~ M^0.15 and vmax ~ M^-0.13 (ASSUMPTION, flex3.muscle_for_mass).
"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import muscle_pcap, PHYS_DEFAULT
from common3 import save

OBS = [(15.0, 20.0, 3.3), (42.0, 154.0, 20.1)]


def model(x):
    eps, tau40, q_tau, q_v, ksh = x
    out = []
    for T, P, fo in OBS:
        ph = dict(PHYS_DEFAULT, T_m=T, Tref=40.0, eps_pp=eps, tau_act=tau40, Q10_tau=q_tau, Q10_v=q_v, vmax=16.4,
                  k_shape=ksh, k_W=1.0)
        fs = np.linspace(0.2, 40, 2000); p = muscle_pcap(fs, ph)
        out.append((p.max(), fs[p.argmax()]))
    return out


def resid(x):
    m = model(x)
    return [np.log(m[0][0] / 20.0), np.log(m[1][0] / 154.0), np.log(m[0][1] / 3.3), np.log(m[1][1] / 20.1)]


if __name__ == "__main__":
    best = None
    for e0 in [0.08, 0.12, 0.18]:
        for t0 in [0.004, 0.008]:
            r = least_squares(resid, [e0, t0, 2.0, 1.6, 0.8], bounds=([0.04, 0.001, 1.2, 1.2, 0.3], [0.3, 0.03, 3.0, 2.5, 1.0]))
            if best is None or r.cost < best.cost: best = r
    m = model(best.x)
    out = dict(params=dict(zip(["eps_pp", "tau40_s", "Q10_tau", "Q10_v", "k_shape"], map(float, best.x))),
               fitted=[dict(T=T, P_obs=P, P_fit=float(mm[0]), f_obs=fo, f_fit=float(mm[1])) for (T, P, fo), mm in zip(OBS, m)],
               note="4 data, 5 parameters with bounds: the fit is NOT unique; the model uses rounded values "
                    "(k_shape 0.80, Q10_tau 2.0, Q10_v 1.6) with eps_pp 0.20 for large axial muscle (assumption)")
    save(out, "muscle_fit.json")
    print(json.dumps(out, indent=1, ensure_ascii=False))
