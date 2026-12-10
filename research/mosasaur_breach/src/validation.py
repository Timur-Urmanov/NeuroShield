"""§6  External check on modern breaching animals.
Calibration set: humpback whale (Segre et al. 2020): ONE global physiological parameter -- the mechanical
muscle power per kg of muscle -- is chosen so that the model's maximum-effort exit speed equals the highest
observed adult exit speed (8.9 m/s) from the deepest reported start (29 m).  Everything else (muscle fraction,
drag augmentation, efficiency, f_max scaling, stall limit) is shared and NOT fitted.
Validation set (never used for fitting): minke whale, basking shark, white shark, spotted dolphin,
plus the humpback full/partial breach ratio, which is not used in the calibration.
"""
import json, os, time
import numpy as np
from common import pmap, evaluate, DAT, animal
from flex import G

COMMON = dict(muscle_frac=0.30, k_swim=1.5, form=1.25, eta_3d=0.85, CL_stall=1.5, NL=8, Ns=208, E_eff=2.0e7)


def species(name, P_spec):
    s = dict(COMMON, P_spec=P_spec)
    if name == "humpback":
        L = 13.0; s.update(L=L, mass=30000.0, rho_b=None, profile="whale", hw=1.0, fin_span=0.30 * L, fin_chord=0.08 * L,
                           heave=0.1 * L, S_fore=6.4, x_fore=0.30, S_hind=0.0, flex=1.5, fin_block=0.12)
    elif name == "minke":
        L = 8.0; s.update(L=L, mass=6000.0, profile="whale", hw=1.0, fin_span=0.27 * L, fin_chord=0.08 * L, heave=0.1 * L,
                          S_fore=0.84, x_fore=0.25, S_hind=0.0, flex=1.5, fin_block=0.12)
    elif name == "basking shark":
        L = 8.0; s.update(L=L, mass=2700.0, profile="shark", hw=1.3, fin_span=0.25 * L, fin_chord=0.07 * L, heave=0.1 * L,
                          S_fore=1.2, x_fore=0.30, S_hind=0.0, flex=0.3, fin_block=0.12)
    elif name == "white shark":
        L = 4.5; s.update(L=L, mass=1000.0, profile="shark", hw=1.3, fin_span=0.27 * L, fin_chord=0.08 * L, heave=0.1 * L,
                          S_fore=0.5, x_fore=0.30, S_hind=0.0, flex=0.3, fin_block=0.12, rho_b=None)
    elif name == "spotted dolphin":
        L = 2.0; s.update(L=L, mass=100.0, profile="whale", hw=1.0, fin_span=0.25 * L, fin_chord=0.07 * L, heave=0.1 * L,
                          S_fore=0.07, x_fore=0.25, S_hind=0.0, flex=1.5, fin_block=0.12)
    elif name == "mosasaur":
        L = 13.0; s.update(L=L, mass=8000.0, fin_span=2.0, fin_chord=0.8, heave=1.3, flex=0.5)
    s["f_max"] = 1.0 * (s["L"] / 13.0) ** -0.87
    return s


def dt_for(L):
    return 2.5e-4 * min(1.0, L / 13.0)


# start depth (m) and approach angle (deg) of the observed events
OBS = {
    "humpback": dict(depth=29.0, angle=70.0, v_obs_mean=6.1, v_obs_sd=1.8, v_obs_max=8.9, set="calibration"),
    "minke": dict(depth=20.0, angle=60.0, v_obs_mean=2.7, v_obs_sd=0.6, v_obs_max=3.4, set="validation"),
    "basking shark": dict(depth=28.0, angle=76.0, v_obs_mean=5.0, v_obs_sd=0.6, v_obs_max=5.7, set="validation"),
    "white shark": dict(depth=20.0, angle=70.0, v_obs_mean=4.8, v_obs_sd=None, v_obs_max=6.5, set="validation"),
    "spotted dolphin": dict(depth=None, angle=45.0, v_obs_mean=8.2, v_obs_sd=None, v_obs_max=None, set="validation"),
}


def run_max(name, P_spec):
    o = OBS.get(name, dict(depth=29.0, angle=70.0))
    s = species(name, P_spec)
    ru = o["depth"] / np.sin(np.radians(o["angle"])) if o.get("depth") else 6.0 * s["L"]
    # no active attitude control (CL = 0): an autopilot tuned for the mosasaur's 1 m^2 flippers saturates
    # on a humpback's 6.4 m^2 flippers and its drag -- a controller artefact, not a property of the animal
    return (s, dict(gam1=o["angle"], attitude_on=0), float(ru), dict(dt=dt_for(s["L"])))


if __name__ == "__main__":
    t0 = time.time(); OUT = {}
    # -------- calibration: bisection on P_spec for humpback v_exit = 8.9 m/s
    lo, hi = 10.0, 400.0
    hist = []
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        r = evaluate(run_max("humpback", mid)); hist.append((mid, r["v_head_exit"]))
        if r["v_head_exit"] < 8.9: lo = mid
        else: hi = mid
    Pcal = 0.5 * (lo + hi)
    OUT["calibration"] = dict(P_spec=Pcal, hist=hist, target="humpback max exit speed 8.9 m/s from 29 m depth at 70 deg")
    print("calibrated P_spec =", Pcal, "W/kg muscle;", Pcal * 0.3, "W/kg body", flush=True)

    # -------- predictions (max effort) for every species with the calibrated physiology
    names = ["humpback", "minke", "basking shark", "white shark", "spotted dolphin", "mosasaur"]
    res = pmap([run_max(n, Pcal) for n in names])
    OUT["max_effort"] = {n: dict(**r, **OBS.get(n, {})) for n, r in zip(names, res)}
    for n, r in zip(names, res):
        print(f"{n:16s} v_exit_max={r['v_head_exit']:.2f} m/s  regime={r['regime']} clear={r['max_clear']:+.2f}  obs={OBS.get(n)}",
              flush=True)

    # -------- regime vs exit speed (effort scan) and the humpback full/partial ratio
    scan = {}
    for n in ["humpback", "basking shark", "white shark", "minke", "spotted dolphin"]:
        jobs = []; meta = []
        for ang in ([20, 35, 50, 65, 80] if n == "humpback" else [OBS[n]["angle"]]):
            for eff in [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7]:
                s = species(n, Pcal * eff)
                ru = (OBS[n]["depth"] or 6 * s["L"]) / np.sin(np.radians(ang)) if OBS[n]["depth"] else 6 * s["L"]
                jobs.append((s, dict(gam1=ang, attitude_on=0), float(ru), dict(dt=dt_for(s["L"]))))
                meta.append(dict(angle=ang, effort=eff))
        rr = pmap(jobs)
        scan[n] = [dict(**m, **r) for m, r in zip(meta, rr)]
        print(n, "scan done", flush=True)
    OUT["scan"] = scan

    # critical exit speed for full clearance per angle (humpback) -> predicted fraction of full breaches
    hb = scan["humpback"]; vcrit = {}
    for ang in sorted(set(r["angle"] for r in hb)):
        rows = sorted([r for r in hb if r["angle"] == ang], key=lambda r: r["v_head_exit"])
        v = [r["v_head_exit"] for r in rows]; c = [r["max_clear"] for r in rows]
        vc = None
        for i in range(1, len(v)):
            if c[i - 1] <= 0 < c[i]:
                vc = v[i - 1] + (v[i] - v[i - 1]) * (-c[i - 1]) / (c[i] - c[i - 1]); break
        vcrit[ang] = vc
    OUT["humpback_vcrit"] = vcrit
    rng = np.random.default_rng(0)
    vs = rng.normal(6.1, 1.8, 20000); angs = rng.uniform(14, 82, 20000)
    A = np.array(sorted(vcrit)); VC = np.array([vcrit[a] if vcrit[a] is not None else np.inf for a in A])
    vc_s = np.interp(angs, A, VC)
    OUT["humpback_full_fraction_pred"] = float(np.mean(vs > vc_s))
    OUT["humpback_full_fraction_obs"] = 105 / 144
    print("vcrit", vcrit, "pred full fraction", OUT["humpback_full_fraction_pred"], "obs", 105 / 144, flush=True)
    json.dump(OUT, open(os.path.join(DAT, "validation.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print("time", time.time() - t0)
