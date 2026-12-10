"""Independent verification of the body models (baseline rigid v1 and the new multibody model).
Writes results/data/verify_body.json and figures v2_*.png"""
import sys, os, json, importlib.util
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from flex import Animal, simulate, unpack_record, RHO, G, NW, _Gb

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figs"); DAT = os.path.join(ROOT, "results", "data")
spec = importlib.util.spec_from_file_location("baseline", os.path.join(ROOT, "baseline_v1", "breach.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
OUT = {}


def cg_hist(an, D):
    pts = D["pts"]; i = an.link_of; d = an.d_s
    P0 = pts[:, i, :]; P1 = pts[:, i + 1, :]
    e = (P0 - P1) / an.lk[i][None, :, None]
    xs = P0 - d[None, :, None] * e
    return (an.m[None, :, None] * xs).sum(1) / an.M


def energy_residual(an, D):
    E = D["KEb"] + D["KEf"] + D["PEg"] + D["PEb"] + D["PEel"]
    W = D["W_thrust"] + D["W_drag"] + D["W_flip"] + D["W_act"] + D["W_passdamp"] + D["W_am"]
    res = (E - E[0]) - W
    scale = max(np.abs(D["W_thrust"]).max(), np.abs(E - E[0]).max(), 1.0)
    return res, scale, E, W


# ---------------------------------------------------------------- 1. baseline segment convergence
print("1. baseline v1 segment convergence")
b = []
for N in [50, 100, 200, 400]:
    mo = B.Mosasaur(N=N)
    rv = B.simulate(mo, 90, runup=80); rh = B.simulate(mo, 45, runup=80)
    b.append(dict(N=N, v_exit=rv["v_head_exit"], tail90=float(rv["max_clear"]), frac90=rv["max_frac_out"],
                  clear45=float(rh["max_clear"]), air45=rh["airborne_time"]))
    print(b[-1], flush=True)
OUT["baseline_segments"] = b

# ---------------------------------------------------------------- 2. new model: stations / links / dt
print("2. multibody convergence")
conv = []
for Ns in [52, 104, 208, 416]:
    for NL in [1, 8]:
        an = Animal(NL=NL, Ns=Ns)
        for ang in [90, 45]:
            r = simulate(an, dict(gam1=ang), dt=2.5e-4)
            conv.append(dict(test="Ns", NL=NL, Ns=an.Ns, angle=ang, v_exit=r["v_head_exit"], clear=r["max_clear"],
                             frac=r["max_frac_out"], air=r["airborne_time"]))
            print(conv[-1], flush=True)
for NL, dt in [(4, 2.5e-4), (6, 2.5e-4), (8, 2.5e-4), (12, 1.25e-4), (16, 1e-4), (24, 5e-5)]:
    an = Animal(NL=NL, Ns=240 if NL == 24 else 208)
    for ang in [90, 60, 45]:
        try:
            r = simulate(an, dict(gam1=ang), dt=dt)
            conv.append(dict(test="NL", NL=NL, Ns=an.Ns, angle=ang, dt=dt, v_exit=r["v_head_exit"],
                             clear=r["max_clear"], frac=r["max_frac_out"], air=r["airborne_time"]))
        except Exception as e:
            conv.append(dict(test="NL", NL=NL, angle=ang, dt=dt, error=str(e)))
        print(conv[-1], flush=True)
for dt in [1e-3, 5e-4, 2.5e-4, 1.25e-4]:
    an = Animal(NL=8)
    try:
        r = simulate(an, dict(gam1=45), dt=dt)
        conv.append(dict(test="dt", NL=8, Ns=an.Ns, angle=45, dt=dt, v_exit=r["v_head_exit"], clear=r["max_clear"],
                         frac=r["max_frac_out"], air=r["airborne_time"]))
    except Exception as e:
        conv.append(dict(test="dt", dt=dt, error=str(e)))
    print(conv[-1], flush=True)
OUT["multibody_convergence"] = conv

# ---------------------------------------------------------------- 3. energy ledger, full model
print("3. energy ledger")
fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
led = {}
for k, (NL, ang, ctrl) in enumerate([(1, 90, {}), (8, 45, {}), (8, 45, dict(curv_amp=-1.0, curv_t0=0.0))]):
    an = Animal(NL=NL)
    c = dict(gam1=ang); c.update(ctrl)
    r = simulate(an, c, dt=2.5e-4, rec_every=8)
    D = unpack_record(an, r["R"])
    res, scale, E, W = energy_residual(an, D)
    led[f"NL{NL}_a{ang}_{'curl' if ctrl else 'plain'}"] = dict(max_abs_residual_J=float(np.abs(res).max()),
                                                               rel_to_scale=float(np.abs(res).max() / scale),
                                                               scale_J=float(scale))
    a = axs[k]
    for key in ["W_thrust", "W_drag", "W_flip", "W_act", "W_passdamp", "W_am"]:
        a.plot(D["t"], D[key] / 1e3, label=key)
    a.plot(D["t"], (E - E[0]) / 1e3, "k", lw=2, label="ΔE мех.")
    a.plot(D["t"], res / 1e3, "r--", lw=2, label="невязка")
    a.set_title(f"звеньев {NL}, угол {ang}° {'+ изгиб при выходе' if ctrl else ''}\n"
                f"макс. невязка {np.abs(res).max()/1e3:.2f} кДж = {100*np.abs(res).max()/scale:.3f}% масштаба", fontsize=9)
    a.set_xlabel("t, с (от старта полной модели)"); a.set_ylabel("кДж"); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "v2_energy_ledger.png"), dpi=110)
OUT["energy_ledger"] = led
print(led, flush=True)

# ---------------------------------------------------------------- 4. momentum conservation
print("4. momenta")
mom = {}
an = Animal(NL=8)
n = an.NL + 2
# (a) 'space': no gravity, no water, muscles bend the body -> P and L(about CG) must be conserved
y0 = np.zeros(2 * n + NW); y0[2:n] = 0.3; y0[n] = 3.0; y0[n + 1] = 1.0
r = simulate(an, dict(attitude_on=0, curv_amp=1.0, curv_t0=0.0, curv_ramp=0.3, curv_dur=0.6), y0=y0,
             gravity_on=0, hydro_on=0, thrust_on=0, dt=2.5e-4, tmax=2.0, rec_every=8)
D = unpack_record(an, r["R"])
cg = cg_hist(an, D); t = D["t"]
vcg = np.gradient(cg, t, axis=0)
# angular momentum about CG from station kinematics
def ang_mom(an, D, cg):
    pts = D["pts"]; i = an.link_of; d = an.d_s
    P0 = pts[:, i, :]; P1 = pts[:, i + 1, :]; e = (P0 - P1) / an.lk[i][None, :, None]
    xs = P0 - d[None, :, None] * e
    vs = np.gradient(xs, D["t"], axis=0)
    rr = xs - cg[:, None, :]; vv = vs - np.gradient(cg, D["t"], axis=0)[:, None, :]
    return (an.m[None, :] * (rr[:, :, 0] * vv[:, :, 1] - rr[:, :, 1] * vv[:, :, 0])).sum(1)
Lc = ang_mom(an, D, cg)
bend = np.degrees(np.abs(D["pts"][:, 0, 1] - D["pts"][:, -1, 1]).max())
mom["space"] = dict(max_dv_cg=float(np.abs(vcg[2:-2] - vcg[2]).max()), v_cg=vcg[2].tolist(),
                    L0=float(Lc[2]), max_dL=float(np.abs(Lc[2:-2] - Lc[2]).max()),
                    I_omega_scale=float(an.I_cg * 1.0))
# (b) air: gravity only, active bending -> CG parabola, L about CG constant
y0 = np.zeros(2 * n + NW); y0[1] = 20.0; y0[2:n] = np.radians(60); y0[n] = 6.0; y0[n + 1] = 8.0
r = simulate(an, dict(attitude_on=0, curv_amp=-1.0, curv_t0=0.1, curv_ramp=0.3), y0=y0, hydro_on=0,
             thrust_on=0, dt=2.5e-4, tmax=1.5, rec_every=8)
D = unpack_record(an, r["R"]); cg = cg_hist(an, D); t = D["t"]
x0, z0 = cg[2]; vx0, vz0 = np.gradient(cg, t, axis=0)[2]
tt = t - t[2]
para = np.c_[x0 + vx0 * tt, z0 + vz0 * tt - 0.5 * G * tt ** 2]
Lc = ang_mom(an, D, cg)
mom["air_ballistic"] = dict(max_dev_from_parabola_m=float(np.abs(cg[2:-2] - para[2:-2]).max()),
                            max_dL=float(np.abs(Lc[2:-2] - Lc[2]).max()), L0=float(Lc[2]))
print(mom, flush=True)
OUT["momentum"] = mom
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for j in range(0, len(t), 12):
    ax[0].plot(D["pts"][j, :, 0], D["pts"][j, :, 1], c=plt.cm.viridis(j / len(t)), lw=1.5)
ax[0].plot(cg[:, 0], cg[:, 1], "r-", lw=2, label="ЦМ (модель)"); ax[0].plot(para[:, 0], para[:, 1], "k--", label="парабола")
ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("В воздухе: активный изгиб не меняет траекторию ЦМ")
ax[1].plot(t, (cg[:, 1] - para[:, 1]) * 1e3); ax[1].set_ylabel("отклонение ЦМ от параболы, мм"); ax[1].set_xlabel("t, с")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "v2_ballistic.png"), dpi=110)

# ---------------------------------------------------------------- 5. added mass on crossing the surface
print("5. added-mass formulations")
am = {}
for prof, R_ in [("cylinder", 0.5)]:
    for mode, name in [(0, "диссипативная (модель)"), (1, "наивная d(ma v)/dt"), (2, "ma*dv/dt (baseline-подобная)")]:
        for direction in ["exit", "entry"]:
            an = Animal(NL=1, profile=prof, R=R_, rho_b=1025.0, k_swim=0.0, wave_amp=0.0, Cd_n=0.0,
                        kappa_ax=0.0, S_fore=0, S_hind=0, CD0_fl=0.0)
            n = 3
            # horizontal-ish crossing at 30 deg so the *normal* added mass (large) changes
            ang = np.radians(30.0) if direction == "exit" else np.radians(-30.0)
            y0 = np.zeros(2 * n + NW)
            if direction == "exit":
                y0[0] = -1.0 * np.cos(ang); y0[1] = -2.0; y0[2] = ang
                vv = 6.0; y0[n] = vv * np.cos(ang); y0[n + 1] = vv * np.sin(ang)
            else:
                y0[0] = 0; y0[1] = 3.0; y0[2] = ang
                vv = 6.0; y0[n] = vv * np.cos(ang); y0[n + 1] = vv * np.sin(ang)
            r = simulate(an, dict(attitude_on=0), y0=y0, thrust_on=0, am_mode=mode, dt=2.5e-4, tmax=1.6,
                         rec_every=4)
            D = unpack_record(an, r["R"])
            E = D["KEb"] + D["KEf"] + D["PEg"] + D["PEb"] + D["PEel"]
            am[f"{name}|{direction}"] = dict(dE_total_J=float(E[-1] - E[0]), W_am_ledger_J=float(D["W_am"][-1]),
                                             E0_kin_J=float(D["KEb"][0]))
print(json.dumps(am, ensure_ascii=False, indent=1), flush=True)
OUT["added_mass"] = am

# ---------------------------------------------------------------- 6. mass / buoyancy centres
print("6. mass vs buoyancy")
mb = {}
for lf in [0.0, 0.03, 0.06]:
    an = Animal(NL=1, lung_frac=lf)
    # fully submerged, horizontal, at rest: torque about CG = rho g V (x_cb - x_cg) (sign: CB ahead of CG -> nose up)
    n = 3; y0 = np.zeros(2 * n + NW); y0[1] = -10.0; y0[2] = 0.0
    r = simulate(an, dict(attitude_on=0), y0=y0, thrust_on=0, dt=1e-4, tmax=0.002, rec_every=1)
    # analytic angular acceleration (no added mass): tau / I_cg
    tau = RHO * G * an.V * (an.xcg - an.xcb)  # buoyancy at x_cb: lever (x_cg - x_cb) along -e ... nose-up if x_cb < x_cg
    mb[f"lung{lf}"] = dict(M=an.M, V=an.V, rho_mean=an.rho_mean, x_cg=an.xcg, x_cb=an.xcb,
                           net_buoyancy_N=float((RHO * an.V - an.M) * G), torque_Nm=float(tau))
print(mb, flush=True)
OUT["mass_buoyancy"] = mb

# ---------------------------------------------------------------- 7. analytic passive exit
print("7. analytic passive vertical exit of a neutrally buoyant rod")
pe = []
for Fr0 in [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6]:
    Lr = 13.0; Rr = 0.05
    an = Animal(NL=1, profile="cylinder", L=Lr, R=Rr, rho_b=1025.0, k_swim=0, wave_amp=0, Cd_n=0, kappa_ax=0,
                S_fore=0, S_hind=0, CD0_fl=0, Ns=416)
    n = 3; v0 = Fr0 * np.sqrt(G * Lr)
    y0 = np.zeros(2 * n + NW); y0[1] = -0.2; y0[2] = np.pi / 2; y0[n + 1] = v0
    r = simulate(an, dict(attitude_on=0), y0=y0, thrust_on=0, dt=2.5e-4, tmax=8, rec_every=4)
    D = unpack_record(an, r["R"])
    head = D["pts"][:, 0, 1]
    smax_num = head.max() + 0.2 * 0 - 0.0
    # exact (smoothed waterline) prediction by energy: 1/2 M v0^2 = U(s) - U(s0)
    def U(zhead):
        zs = zhead - an.xs
        return np.sum(an.m * G * zs) + np.sum(-RHO * G * an.vol * np.array([_Gb(z, b) for z, b in zip(zs, an.h)]))
    E0 = 0.5 * an.M * v0 ** 2 + U(-0.2)
    zz = np.linspace(-0.2, 3 * Lr, 6000); UU = np.array([U(z) for z in zz])
    idx = np.where(UU > E0)[0]
    smax_exact = zz[idx[0]] if idx.size else np.inf
    smax_closed = Fr0 * Lr if Fr0 < 1 else np.inf    # thin-rod closed form s = v0 sqrt(L/g)
    # after full exit: speed predicted sqrt(v0^2 - gL)
    vz = np.gradient(head, D["t"])
    out_full = (head - Lr) > 0.2
    v_after_num = float(vz[np.argmax(out_full)]) if out_full.any() else None
    # thin rod: emerging costs M g L/2, then the measured point (tail 0.2 m above water) costs another 0.2 m of
    # ballistic rise (start: head at -0.2 m, still fully submerged and neutral -> free):  v^2 = v0^2 - gL - 2 g 0.2
    v_after_closed = float(np.sqrt(v0 ** 2 - G * Lr - 2 * G * 0.2)) if Fr0 > 1 else None
    pe.append(dict(Fr0=Fr0, smax_num=float(head.max() + 0.0) if Fr0 < 1 else None,
                   smax_exact_energy=float(smax_exact) if np.isfinite(smax_exact) else None,
                   smax_closed=float(smax_closed) if np.isfinite(smax_closed) else None,
                   full_exit=bool(out_full.any()), v_after_num=v_after_num, v_after_closed=v_after_closed))
    print(pe[-1], flush=True)
OUT["analytic_exit"] = pe
fig, ax = plt.subplots(figsize=(6, 4.5))
F = [p["Fr0"] for p in pe if p["Fr0"] < 1]
ax.plot(F, [p["smax_num"] / 13 for p in pe if p["Fr0"] < 1], "o", ms=9, label="модель (мультитело)")
ff = np.linspace(0, 1, 50); ax.plot(ff, ff, "k-", label="аналитика s/L = Fr (тонкий стержень)")
ax.set_xlabel("Fr₀ = v₀/√(gL)"); ax.set_ylabel("макс. выход головы / L")
ax.set_title("Пассивный выход нейтрального стержня\n(без сопротивления и тяги)"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "v2_analytic_exit.png"), dpi=110)

# ---------------------------------------------------------------- 8. baseline -> new rigid decomposition
print("8. decomposition baseline v1 -> new rigid model (45 deg and 90 deg)")
dec = []
steps = [("v2 жёсткая, все эффекты", {}, {}),
         ("без ласт и автопилота", dict(S_fore=0.0, S_hind=0.0), dict(attitude_on=0)),
         ("+ без присоединённой массы", dict(S_fore=0.0, S_hind=0.0, am_scale=0.0), dict(attitude_on=0))]
for name, akw, ck in steps:
    for ang in [90, 45]:
        an = Animal(NL=1, **akw); c = dict(gam1=ang); c.update(ck)
        r = simulate(an, c, dt=5e-4)
        dec.append(dict(step=name, angle=ang, v_exit=r["v_head_exit"], clear_strict=r["max_clear"],
                        clear_centre=r["max_clear_centre"], frac=r["max_frac_out"]))
        print(dec[-1], flush=True)
OUT["decomposition"] = dec

json.dump(OUT, open(os.path.join(DAT, "verify_body.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("done")
