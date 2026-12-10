"""Shared helpers for Phase III."""
import os, sys, json, functools
import numpy as np
from multiprocessing import Pool
from flex3 import Animal, simulate, classify, criteria, REGIMES

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figs")
DAT = os.path.join(ROOT, "results", "data")
ANIM = os.path.join(ROOT, "results", "anim")
for d_ in (FIG, DAT, ANIM): os.makedirs(d_, exist_ok=True)

# v2 base (all biological switches off) -> must reproduce v2 numbers
BASE2 = dict(L=13.0, mass=8000.0, P_spec=120.0, f_max=1.0, k_swim=1.5, CL_stall=1.5, flex=0.5, NL=8, Ns=208)
OPT2 = {"gam1": 40.9, "gam2": 90.0, "d_switch": 5.92, "curv_amp": 0.52, "curv_mode": 0, "curv_t0": 0.04,
        "flip_after_exit": 1, "gam_post": 23.0}


def _key(d):
    return json.dumps(d, sort_keys=True, default=str)


@functools.lru_cache(maxsize=48)
def _animal(key):
    return Animal(**json.loads(key))


def animal(**kw):
    return _animal(_key(kw))


def evaluate(job):
    akw, ctrl, runup, sim_kw = job
    try:
        an = animal(**akw)
        r = simulate(an, ctrl, runup=runup, **(sim_kw or {}))
    except Exception as e:
        return dict(error=repr(e), regime=-1)
    out = {k: (float(v) if np.isscalar(v) else None) for k, v in r.items() if k not in ("R", "y", "ctrl", "o2")}
    out["regime"] = classify(r, an.L)
    out.update({"crit_" + k: v for k, v in criteria(r, an.L).items()})
    out["L"] = an.L; out["M"] = an.M; out["P_max"] = an.P_max; out["rho_mean"] = an.rho_mean
    return out


def pmap(jobs, procs=4):
    with Pool(procs) as pool:
        return pool.map(evaluate, jobs, chunksize=max(1, len(jobs) // (procs * 8)))


def save(obj, name):
    json.dump(obj, open(os.path.join(DAT, name), "w"), indent=1, ensure_ascii=False, default=float)


def load(name):
    return json.load(open(os.path.join(DAT, name)))
