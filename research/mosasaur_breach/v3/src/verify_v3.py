"""Phase III verification (results/data/verify_v3.json, figs/v3_*.png).
 1 regression: all switches off == v2 (bit-identical)
 2 energy ledger with compressible gas (isothermal / adiabatic / stiff chest), contour, physiology
 3 static buoyancy: neutral depth from the model vs closed form
 4 analytic passive exit of a gas-filled neutral rod (energy integral of the exact potential)
 5 momentum in space, ballistic CG after full exit (thrust/flippers/gas forces vanish in air)
 6 gas p-dV work vs buoyancy potential (no double counting)
 7 convergence in dt / stations / links with all mechanisms on
 8 stiffness eigen-analysis: why NL=24 was unstable; stable runs at NL=24, 32
 9 contour criterion against geometry
"""
import os, sys, json, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import flex as F2
import flex3 as F3
from flex3 import Animal, simulate, unpack_record, RHO, G, NW, HYPOTHESES, net_buoyancy, gas_volume_ratio
from common3 import BASE2, OPT2, FIG, DAT, save

OUT = {}
t0 = time.time()
ALL = dict(lungs=True, vol_drag=True, contour=True, physiology=True,
           phys=dict(HYPOTHESES["D_endotherm"], k_W=5.0))


def ledger(an, D):
    E = D["KEb"] + D["KEf"] + D["PEg"] + D["PEb"] + D["PEgas"] + D["PEel"]
    W = D["W_thrust"] + D["W_drag"] + D["W_flip"] + D["W_act"] + D["W_passdamp"] + D["W_am"]
    res = (E - E[0]) - W
    scale = max(np.abs(D["W_thrust"]).max(), np.abs(E - E[0]).max(), 1.0)
    return res, scale, E, W


# ------------------------------------------------------------------ 1 regression
reg = {}
for name, ctrl in [("vertical", dict(gam1=90)), ("45", dict(gam1=45)), ("optimum_v2", OPT2)]:
    r2 = F2.simulate(F2.Animal(**BASE2), ctrl, runup=80.0, dt=2.5e-4)
    r3 = simulate(Animal(**BASE2), ctrl, runup=80.0, dt=2.5e-4)
    reg[name] = dict(v2=r2["max_clear"], v3=r3["max_clear"], diff=abs(r2["max_clear"] - r3["max_clear"]))
OUT["regression_v2"] = reg
print("1", reg, flush=True)

# ------------------------------------------------------------------ 2 energy ledger
led = {}
fig, axs = plt.subplots(1, 5, figsize=(27, 4.5))
cases = [("gas isothermal", dict(lungs=True, n_poly=1.0), dict(gam1=60)),
         ("gas adiabatic + stiff chest", dict(lungs=True, n_poly=1.4, K_cw=3e4), dict(gam1=60)),
         ("gas + roll 60°", dict(lungs=True, roll_model=True), dict(gam1=45, roll=60, roll_depth=8, roll_rate=60)),
         ("all mechanisms", ALL, OPT2),
         ("caudal-fin lift (fluke)", dict(fin_lift=True, fin_orient="horizontal", lungs=True), dict(gam1=60))]
for k, (name, kw, ctrl) in enumerate(cases):
    an = Animal(**BASE2, **kw)
    r = simulate(an, ctrl, runup=30.0, dt=2.5e-4, rec_every=8)
    D = unpack_record(an, r["R"])
    res, scale, E, W = ledger(an, D)
    led[name] = dict(max_abs_residual_J=float(np.abs(res).max()), rel=float(np.abs(res).max() / scale), scale_J=float(scale))
    a = axs[k]
    for key in ["W_thrust", "W_drag", "W_flip", "W_act", "W_passdamp", "W_am"]:
        a.plot(D["t"], D[key] / 1e3, label=key)
    a.plot(D["t"], (D["PEgas"] - D["PEgas"][0]) / 1e3, "c", lw=2, label="ΔU газа (плавучесть)")
    a.plot(D["t"], (E - E[0]) / 1e3, "k", lw=2, label="ΔE мех.")
    a.plot(D["t"], res / 1e3, "r--", lw=2, label="невязка")
    a.set_title(f"{name}\nневязка {np.abs(res).max()/1e3:.3f} кДж = {100*np.abs(res).max()/scale:.4f}%", fontsize=9)
    a.set_xlabel("t, с"); a.set_ylabel("кДж"); a.legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_energy_ledger.png"), dpi=110); plt.close(fig)
OUT["energy_ledger"] = led
print("2", led, flush=True)

# ------------------------------------------------------------------ 3 static buoyancy / neutral depth
an = Animal(**BASE2, lungs=True, fill=1.0)
d = np.linspace(0, 60, 601)
B = np.array([net_buoyancy(an, x) for x in d])
# closed form for the compliant isothermal chest: V_t + V_g0 * P0/(P0+rho g d) = M/rho
Vt, Vg, M = an.V_t, an.V_g0, an.M
s_need = (M / RHO - Vt) / Vg
d_closed = (F3.P0 / s_need - F3.P0) / (RHO * G) if 0 < s_need < 1 else (0.0 if s_need >= 1 else np.inf)
i0 = np.where(np.diff(np.sign(B)) != 0)[0]
d_num = float(d[i0[0]]) if i0.size else (0.0 if B[0] < 0 else None)
# dynamic: hold the animal horizontal at depth with no thrust, measure vertical acceleration sign
dyn = []
for dep in [0.5, 2.0, 5.0, 20.0]:
    n = an.NL + 2
    y0 = np.zeros(2 * n + NW); y0[0] = 0.0; y0[1] = -dep; y0[2:n] = 0.0
    r = simulate(an, dict(gam1=0, attitude_on=0, use_flip=0), y0=y0, thrust_on=0, dt=2.5e-4, tmax=0.3, rec_every=4)
    D = unpack_record(an, r["R"])
    zc = D["pts"][:, :, 1].mean(1)
    acc = 2 * (zc[-1] - zc[0]) / (D["t"][-1] - D["t"][0]) ** 2
    dyn.append(dict(depth=dep, acc_model=float(acc), net_buoy_static=float(net_buoyancy(an, dep + 0.0))))
OUT["neutral_depth"] = dict(closed_form_m=float(d_closed), from_table_m=d_num, rho_mean_surface=an.rho_mean,
                           rho_tissue=an.rho_tissue, V_gas0_L=Vg * 1e3, dynamic=dyn)
print("3", OUT["neutral_depth"], flush=True)

# ------------------------------------------------------------------ 4 analytic exit, gas-filled neutral rod
pe = []
for Fr0 in [0.5, 0.8, 1.2]:
    Lr = 13.0
    an = Animal(NL=1, profile="cylinder", L=Lr, mass=8000.0, lungs=True, fill=1.0, TLC=0.08, x_lung=(0.2, 0.6),
                e_lung=0.0, k_swim=0, wave_amp=0, Cd_n=0, kappa_ax=0, S_fore=0, S_hind=0, CD0_fl=0, Ns=416,
                f_bone=0.0, f_fat=0.0, muscle_frac=0.3)
    n = 3; v0 = Fr0 * np.sqrt(G * Lr)
    y0 = np.zeros(2 * n + NW); y0[1] = -0.5; y0[2] = np.pi / 2; y0[n + 1] = v0
    r = simulate(an, dict(attitude_on=0, use_flip=0), y0=y0, thrust_on=0, dt=2.5e-4, tmax=6, rec_every=4)
    D = unpack_record(an, r["R"])
    head = D["pts"][:, 0, 1]
    # exact prediction: 1/2 M v0^2 + U(z0) = U(z_max)  with U = PEg + PEb + PEgas of the rigid vertical rod
    an_ = an
    def U(zh):
        zs = zh - an_.xs
        ug = np.sum(an_.m * G * zs)
        ub = np.sum(-RHO * G * an_.vt * np.array([F3._Gb(z, b) for z, b in zip(zs, an_.h)]))
        ugas = np.sum([RHO * G * an_.vg0[s] * F3._Hgas(an_.Hb[s], an_.h[s], zs[s], an_.Sint, an_.dgrid[1])
                       for s in range(an_.Ns) if an_.vg0[s] > 0])
        return ug + ub + ugas
    E0 = 0.5 * an.M * v0 ** 2 + U(-0.5)
    zz = np.linspace(-0.5, 2.5 * Lr, 3000); UU = np.array([U(z) for z in zz])
    idx = np.where(UU > E0)[0]
    zmax_exact = float(zz[idx[0]]) if idx.size else None
    pe.append(dict(Fr0=Fr0, zmax_num=float(head.max()), zmax_exact=zmax_exact,
                   rel_err=(abs(head.max() - zmax_exact) / zmax_exact) if zmax_exact else None))
OUT["analytic_exit_gas"] = pe
print("4", pe, flush=True)

# ------------------------------------------------------------------ 5 momentum in space, ballistic after exit
an = Animal(**BASE2, lungs=True, contour=True)
n = an.NL + 2
y0 = np.zeros(2 * n + NW); y0[2:n] = np.linspace(0, 0.3, an.NL); y0[n:n + 2] = [1.0, 0.5]; y0[n + 2:2 * n] = 0.2
r = simulate(an, dict(gam1=0, curv_amp=1.0, attitude_on=0), y0=y0, gravity_on=0, hydro_on=0, thrust_on=0, dt=2.5e-4,
             tmax=3.0, rec_every=10)
D = unpack_record(an, r["R"])
# CG from points: mass-weighted station positions reconstructed from the joint polyline
def cg_hist(an, D):
    pts = D["pts"]; i = an.link_of; d_ = an.d_s
    P0_ = pts[:, i, :]; P1 = pts[:, i + 1, :]
    e = (P0_ - P1) / an.lk[i][None, :, None]
    xs = P0_ - d_[None, :, None] * e
    return (an.m[None, :, None] * xs).sum(1) / an.M
cgh = cg_hist(an, D)
vcg = np.gradient(cgh, D["t"], axis=0)
OUT["momentum_space"] = dict(dP_rel=float(np.abs(vcg - vcg[0]).max() / max(np.abs(vcg[0]).max(), 1e-9)))
# ballistic after full exit: (a) contour+roll+caudal-fin lift, v2 optimum with roll 90; (b) lungs+contour, 300 W/kg vertical
bal = {}
for bname, akw_b, ctrl_b in [("contour+roll+fin_lift", dict(BASE2, contour=True, roll_model=True, fin_lift=True),
                              dict(OPT2, roll=90, roll_depth=8, roll_rate=60)),
                             ("lungs+contour, 300 W/kg", dict(BASE2, lungs=True, contour=True, P_spec=300.0), dict(gam1=90))]:
    an = Animal(**akw_b)
    r = simulate(an, ctrl_b, runup=80.0, dt=2.5e-4, rec_every=4)
    D = unpack_record(an, r["R"])
    cgh = cg_hist(an, D)
    air = D["clear"] > 0.05
    if air.sum() > 20:
        tt = D["t"][air]; zc = cgh[air, 1]; xc = cgh[air, 0]
        pz = np.polyfit(tt, zc, 2); px = np.polyfit(tt, xc, 1)
        bal[bname] = dict(max_clear=float(r["max_clear"]), g_fit=float(-2 * pz[0]), dev_z_m=float(np.abs(np.polyval(pz, tt) - zc).max()),
                          dev_x_m=float(np.abs(np.polyval(px, tt) - xc).max()), airborne_s=float(tt[-1] - tt[0]),
                          thrust_in_air_max_N=float(np.abs(D["T"][air]).max()), Fbuoy_in_air_max_N=float(np.abs(D["Fbuoy"][air]).max()))
    else:
        bal[bname] = dict(max_clear=float(r["max_clear"]), note="no full exit")
OUT["ballistic_all_mechanisms"] = bal
print("5", OUT["momentum_space"], bal, flush=True)

# ------------------------------------------------------------------ 6 gas pdV vs buoyancy potential
an = Animal(**BASE2, lungs=True)
r = simulate(an, dict(gam1=80), runup=60.0, dt=2.5e-4, rec_every=8)
D = unpack_record(an, r["R"])
res, scale, E, W = ledger(an, D)
res_double = res - D["W_gas"]
OUT["gas_double_counting"] = dict(W_gas_by_gas_J=float(D["W_gas"][-1]), dU_gas_buoyancy_J=float(D["PEgas"][-1] - D["PEgas"][0]),
                                  residual_correct_J=float(np.abs(res).max()),
                                  residual_if_pdV_added_J=float(np.abs(res_double).max()))
print("6", OUT["gas_double_counting"], flush=True)

# ------------------------------------------------------------------ 7 convergence with all mechanisms
conv = {}
for name, kw, sk in [("dt 2.5e-4", {}, dict(dt=2.5e-4)), ("dt 1.25e-4", {}, dict(dt=1.25e-4)), ("dt 6.25e-5", {}, dict(dt=6.25e-5)),
                     ("Ns 104", dict(Ns=104), dict(dt=2.5e-4)), ("Ns 416", dict(Ns=416), dict(dt=2.5e-4)),
                     ("NL 6", dict(NL=6), dict(dt=2.5e-4)), ("NL 12", dict(NL=12), dict(dt=2.5e-4)),
                     ("NL 16", dict(NL=16), dict(dt=1.25e-4))]:
    an = Animal(**dict(BASE2, **ALL, **kw))
    r = simulate(an, OPT2, runup=80.0, **sk)
    conv[name] = dict(clear=float(r["max_clear"]), v=float(r["v_head_exit"]))
    print("7", name, conv[name], flush=True)
OUT["convergence_all"] = conv


# ------------------------------------------------------------------ 8 stiffness eigen-analysis
def jac_eigs(an, state_angle=np.radians(45), v=8.0):
    n = an.NL + 2
    y = np.zeros(2 * n + NW); y[1] = -5.0; y[2:n] = state_angle
    y[n] = v * np.cos(state_angle); y[n + 1] = v * np.sin(state_angle)
    a = an.pack()
    (sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n, ma_ax, e_off, stab, Sint, Hb, k_pass, c_pass, phi_max, k_lim,
     c_lim, tau_max, Kp, Kd, phidot, phi_lat, k_lat, tau_lat, Ug, Pg, Tt, Pt, Ft, sidx, lk) = a
    diag = np.zeros(30 + max(an.NL - 1, 1))
    phi_ref = np.zeros(max(an.NL - 1, 1))
    def f(yy, terms):
        kp, cpp, kl, cl, KP, KD = terms
        return F3.rhs(yy, 0.0, n, an.NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n, ma_ax, e_off, stab, Sint, Hb,
                      kp, cpp, phi_max, kl, cl, tau_max, KP, KD, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, 0.0, 0.0, 0, 1, 1, 1,
                      diag, lk, 0.0)[:2 * n]
    out = {}
    z = np.zeros_like(k_pass)
    for name, terms in [("all", (k_pass, c_pass, k_lim, c_lim, Kp, Kd)),
                        ("passive only", (k_pass, c_pass, k_lim, c_lim, z, z)),
                        ("PD only", (z, z, k_lim, c_lim, Kp, Kd))]:
        J = np.zeros((2 * n, 2 * n)); f0 = f(y, terms)
        for j in range(2 * n):
            e = np.zeros_like(y); e[j] = 1e-6 * max(1.0, abs(y[j]))
            J[:, j] = (f(y + e, terms) - f0) / e[j]
        lam = np.linalg.eigvals(J)
        out[name] = float(np.abs(lam).max())
    # stop-contact stiffness: evaluate with a joint beyond its stop
    return out


eig = {}
for NL in [4, 6, 8, 12, 16, 24, 32]:
    an = Animal(**dict(BASE2, NL=NL))
    e = jac_eigs(an)
    # stop stiffness bound: omega^2 ~ k_lim / I_local
    w_stop = float(np.sqrt((an.k_lim / np.maximum(an.Id, 1e-9)).max())) if NL > 1 else 0.0
    eig[NL] = dict(lam_max_all=e["all"], lam_passive=e["passive only"], lam_PD=e["PD only"], omega_stop_est=w_stop,
                   dt_max_RK4_free=2.78 / e["all"], dt_max_RK4_stop=2.78 / max(w_stop, 1e-9),
                   Id_min=float(an.Id.min()) if NL > 1 else None)
    print("8", NL, eig[NL], flush=True)
OUT["eigen"] = {str(k): v for k, v in eig.items()}
# stable high-NL runs with dt below the stop-contact bound
hi = {}
for NL, dt in [(4, 2.5e-4), (6, 2.5e-4), (8, 2.5e-4), (12, 2.5e-4), (16, 1.25e-4), (24, 2.5e-5), (32, 6.25e-6)]:
    an = Animal(**dict(BASE2, NL=NL))
    tt = time.time()
    r = simulate(an, dict(gam1=45), runup=80.0, dt=dt)
    hi[NL] = dict(dt=dt, clear=float(r["max_clear"]), v=float(r["v_head_exit"]), finite=bool(np.isfinite(r["max_clear"])),
                  cpu_s=time.time() - tt)
    print("8b", NL, hi[NL], flush=True)
OUT["high_NL"] = {str(k): v for k, v in hi.items()}

# ------------------------------------------------------------------ 9 contour criterion
an = Animal(**dict(BASE2, contour=True, NL=1))
n = 3
y0 = np.zeros(2 * n + NW); y0[0] = 0.0; y0[1] = 5.0; y0[2] = 0.0    # horizontal, axis 5 m above water
r = simulate(an, dict(gam1=0, attitude_on=0), y0=y0, gravity_on=0, hydro_on=0, thrust_on=0, dt=2.5e-4, tmax=0.01, rec_every=1)
D = unpack_record(an, r["R"])
p = an.p
sw = np.radians(p["fin_sweep"])
exp_lobe = 5.0 - p["fin_lobe_v"] * p["fin_span"] * np.cos(sw)
exp_body = 5.0 - an.h.max()
exp_fl = 5.0 - (an.h[an.s_fore] + p["fl_drop"])
OUT["contour_check"] = dict(model=float(D["clear"][0]), expected=float(min(exp_lobe, exp_body, exp_fl)),
                            lobe=float(exp_lobe), body=float(exp_body), flipper=float(exp_fl))
print("9", OUT["contour_check"], flush=True)
OUT["cpu_s"] = time.time() - t0
save(OUT, "verify_v3.json")
print("done", time.time() - t0)
