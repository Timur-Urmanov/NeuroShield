"""Shared helpers: base parameter sets, cached animal construction, parallel evaluation."""
import os, json, functools
import numpy as np
from multiprocessing import Pool
from flex import Animal, simulate, classify, REGIMES

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figs")
DAT = os.path.join(ROOT, "results", "data")
ANIM = os.path.join(ROOT, "results", "anim")

# Base scenario of the previous study ("базовый"), now with explicit anatomical assumptions.
BASE = dict(L=13.0, mass=8000.0, P_spec=120.0, f_max=1.0, k_swim=1.5, CL_stall=1.5, flex=0.5, NL=8, Ns=208)
CONS = dict(BASE, mass=10000.0, P_spec=60.0, f_max=0.7, k_swim=3.0, CL_stall=1.2)
OPT = dict(BASE, mass=6000.0, P_spec=200.0, f_max=1.3, k_swim=1.2, CL_stall=1.8)


def scaled(L, base=BASE, f_exp=-0.87, Pspec_exp=0.0, **kw):
    """geometrically similar animal of length L (isometry from the 13 m base)."""
    s = L / base["L"]
    p = dict(base)
    p.update(L=L, mass=base["mass"] * s ** 3, fin_span=2.0 * s, fin_chord=0.8 * s, heave=1.3 * s,
             S_fore=1.0 * s ** 2, S_hind=0.6 * s ** 2, f_max=base["f_max"] * s ** f_exp,
             P_spec=base["P_spec"] * s ** Pspec_exp)
    p.update(kw)
    return p


def _key(d):
    return json.dumps({k: (v if not callable(v) else str(v)) for k, v in sorted(d.items())})


@functools.lru_cache(maxsize=64)
def _animal(key):
    return Animal(**json.loads(key))


def animal(**kw):
    return _animal(_key(kw))


def evaluate(job):
    """job = (animal_kw, ctrl, runup, extra_sim_kw) -> summary dict (no records)."""
    akw, ctrl, runup, sim_kw = job
    an = animal(**akw)
    try:
        r = simulate(an, ctrl, runup=runup, **(sim_kw or {}))
    except Exception as e:     # numerical failure is reported, never hidden
        return dict(error=str(e), regime=-1)
    out = {k: float(v) for k, v in r.items() if k not in ("R", "y", "ctrl")}
    out["regime"] = classify(r, an.L)
    out["L"] = an.L; out["M"] = an.M; out["P_max"] = an.P_max
    return out


def pmap(jobs, procs=4):
    with Pool(procs) as pool:
        return pool.map(evaluate, jobs, chunksize=max(1, len(jobs) // (procs * 8)))
