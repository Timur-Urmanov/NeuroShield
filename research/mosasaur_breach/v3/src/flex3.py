"""
flex3.py -- Phase III model: the v2 multibody body (src/flex.py, unchanged there) extended with
independently switchable biological mechanisms.

  lungs       : tissue composition -> tissue density; compressible respiratory gas (polytropic,
                chest/lung elastic recoil, rigid limit at residual volume), located in a body
                region with a dorsal offset; local hydrostatic pressure; exact buoyancy potential.
  vol_drag    : wetted perimeter of the lung region follows the gas volume.
  roll        : quasi-3D roll of the body about its long axis (rate limited). The vertical-plane
                bending range / stiffness / muscle torque are projections of an ANISOTROPIC spine
                (dorso-ventral vs lateral); fore-flipper lift and hypocercal fin lift rotate with roll.
  physiology  : muscle power from a work-loop (Hill) model p(T, f, eps, eps_dot) per kg of ACTIVE
                muscle, temperature dependent (Q10), plus a metabolic supply limit: aerobic rate +
                finite anaerobic reservoir (fatigue = depletion). Positive and negative work and the
                metabolic cost are integrated separately.
  contour     : full-clearance criterion from the external contour (body section projected on the
                vertical plane, hypocercal fin lobes, adducted flipper tips).
With every switch off, the model is numerically identical to v2 (tested in verify_v3.py).

State vector: [x0, z0, th_1..th_NL, x0', z0', th_1'..th_NL', W_0..W_{NW-1}]
 W: 0 thrust work, 1 drag, 2 flippers, 3 active joint work, 4 passive damping, 5 added-mass loss,
    6 muscle positive mech. work, 7 negative work, 8 anaerobic metabolic energy used,
    9 total metabolic energy, 10 gas p-dV work done BY the gas (internal, information only).
"""
import numpy as np, json, os, sys
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
V2SRC = os.path.join(HERE, "..", "..", "src")
RHO, G, NU, P0 = 1025.0, 9.81, 1.05e-6, 101325.0
FIN_TABLE = os.path.join(HERE, "..", "..", "baseline_v1", "fin_table.json")
NW = 11


# =============================================================================== physiology
PHYS_DEFAULT = dict(
    T_m=35.0,            # muscle temperature, deg C
    sigma0=2.5e5,        # max isometric stress at Tref, Pa (200-300 kPa, vertebrate skeletal muscle)
    eps_pp=0.20,         # peak-to-peak fibre strain per tail-beat cycle (assumption; axial muscle +-10 %)
    vmax=None,           # max shortening velocity at Tref, L0/s (None -> size scaling, see muscle_for_mass)
    G_hill=4.0,          # Hill curvature F0/a
    tau_act=None,        # activation+relaxation time at Tref, s (None -> size scaling)
    k_shape=0.80,        # work-loop shape factor, fitted with Q10s to Dipsosaurus work loops (fit_muscle.py)
    k_W=1.0,             # calibration multiplier of muscle work capacity (the ONLY calibrated muscle factor)
    Tref=35.0, Q10_sigma=1.2, Q10_v=1.6, Q10_tau=2.0,
    rho_m=1060.0,
    active_frac=1.0,     # fraction of locomotor muscle actively driving the tail
    eta_pos=0.25,        # mechanical efficiency of positive work
    c_neg=0.2,           # metabolic cost per J of negative work (relative to 1/eta_pos=4 for positive)
    VO2max=8.0,          # mL O2 / kg body / min (aerobic ceiling)
    e_an=6000.0,         # anaerobic reservoir, J (metabolic) per kg active muscle
    p_an=600.0,          # max anaerobic metabolic rate at Tref, W/kg active muscle
    Q10_met=2.0,
    J_per_mlO2=20.1,
)

HYPOTHESES = {   # muscle temperature and metabolic capacities (see BIOLOGY.md for sources/ranges)
    "A_ectotherm":   dict(T_m=22.0, VO2max=3.0, e_an=6000.0, p_an=600.0, MR_dive=0.3),
    "B_gigantotherm": dict(T_m=28.0, VO2max=4.0, e_an=6000.0, p_an=600.0, MR_dive=0.4),
    "C_intermediate": dict(T_m=32.0, VO2max=12.0, e_an=6000.0, p_an=600.0, MR_dive=1.2),
    "D_endotherm":   dict(T_m=36.0, VO2max=35.0, e_an=6000.0, p_an=600.0, MR_dive=3.0),
}


def muscle_for_mass(M):
    """size scaling of fibre kinetics from the lizard fit (Dipsosaurus, 0.07 kg, 40 C: vmax 16.4 L/s,
    tau 0.0054 s) to body mass M at Tref=35 C.  ASSUMPTION: tau ~ M^0.15, vmax ~ M^-0.13."""
    r = M / 0.07
    tau40 = 0.0054 * r ** 0.15; v40 = 16.4 * r ** -0.13
    return dict(tau_act=tau40 * 2.0 ** 0.5, vmax=v40 / 1.6 ** 0.5)


def muscle_pcap(f, ph):
    """mechanical power capacity per kg ACTIVE muscle at cycle frequency f (work-loop model)."""
    dT = (ph["T_m"] - ph["Tref"]) / 10.0
    s0 = ph["sigma0"] * ph["Q10_sigma"] ** dT
    vm = ph["vmax"] * ph["Q10_v"] ** dT
    tau = ph["tau_act"] * ph["Q10_tau"] ** (-dT)
    v = 2.0 * ph["eps_pp"] * f                       # mean shortening velocity, L0/s
    x = np.clip(v / vm, 0, 1)
    fv = (1 - x) / (1 + ph["G_hill"] * x)            # Hill force-velocity
    kin = np.clip(1.0 - 2.0 * f * tau, 0, 1)         # activation/relaxation penalty
    W = ph["k_W"] * ph["k_shape"] * s0 * ph["eps_pp"] * fv * kin / ph["rho_m"]   # J/kg per cycle
    return f * W


def supply_params(M, m_act, ph):
    dT = (ph["T_m"] - ph["Tref"]) / 10.0
    P_aer = ph["VO2max"] / 60.0 * ph["J_per_mlO2"] * M                    # metabolic W
    P_an = ph["p_an"] * ph["Q10_met"] ** dT * m_act                        # metabolic W
    E0 = ph["e_an"] * m_act                                                # metabolic J
    return P_aer, P_an, E0


# =============================================================================== thrust table
def fin_table(path=None):
    T = json.load(open(path or FIN_TABLE))
    return (np.array([r["k"] for r in T]), np.array([r["CT"] for r in T]),
            np.array([r["CP"] for r in T]), np.array([r["CLmax"] for r in T]))


def build_thrust_table(span, chord, heave, f_max, P_top, eta_3d=0.85, CL_stall=1.5,
                       pcap_W=None, nU=160, nP=41, Umax=30.0):
    """T(U,P): best thrust over f<=f_max with power min(P, Pcap(f)).  pcap_W(f) [W] = muscle
    contraction-mechanics limit (None -> unlimited, i.e. the v2 table)."""
    K, CT_, CP_, CL_ = fin_table()
    S = span * chord; AR = span ** 2 / S; f3d = AR / (AR + 2)
    Ug = np.linspace(0.2, Umax, nU)
    Pg = np.linspace(0.0, max(P_top, 1.0), nP)
    Tt = np.zeros((nU, nP)); Pt = np.zeros((nU, nP)); Ft = np.zeros((nU, nP))
    fs = np.linspace(0.05, f_max, 40)
    Pc = pcap_W(fs) if pcap_W is not None else np.full(fs.size, np.inf)
    for i, U in enumerate(Ug):
        om = 2 * np.pi * fs
        k = om * (chord / 2) / U
        k_ = np.clip(k, K[0], K[-1])
        ct = np.interp(k_, K, CT_); cp = np.interp(k_, K, CP_); cl = np.interp(k_, K, CL_)
        hi = k > K[-1]
        ct[hi] *= (k[hi] / K[-1]) ** 2; cp[hi] *= (k[hi] / K[-1]) ** 2.6; cl[hi] *= (k[hi] / K[-1]) ** 2
        q = 0.5 * RHO * U ** 2 * S
        T = q * ct * f3d; P = q * U * cp / eta_3d
        Vrel2 = U ** 2 + (om * heave) ** 2
        cap = np.minimum(1.0, CL_stall * Vrel2 / (cl * U ** 2))
        T *= cap; P *= cap
        for j, Pa in enumerate(Pg):
            Pa_f = np.minimum(Pa, Pc)
            sc = np.where(P > Pa_f, Pa_f / np.maximum(P, 1e-12), 1.0)
            Tj = T * sc; b = np.argmax(Tj)
            Tt[i, j] = Tj[b]; Pt[i, j] = P[b] * sc[b]; Ft[i, j] = fs[b]
    return Ug, Pg, Tt, Pt, Ft


# =============================================================================== lungs
def gas_volume_ratio(d, n_poly=1.0, K_cw=0.0, vmin=0.2, P_ref=P0):
    """s(d) = V_gas(d) / V_gas(0) for a gas volume relaxed at the surface.
    Polytropic gas  P V^n = P0 V0^n,  mechanical balance  P_gas = P_amb(d) + K_cw (V/V0 - 1)
    (K_cw = 0: fully compliant chest; K_cw -> inf: rigid), and a rigid limit V >= vmin*V0."""
    d = np.atleast_1d(np.asarray(d, float))
    out = np.empty_like(d)
    for k, dk in enumerate(d):
        Pa = P_ref + RHO * G * max(dk, 0.0)
        lo, hi = vmin, 1.0
        f = lambda s: P_ref * s ** (-n_poly) - (Pa + K_cw * (s - 1.0))
        if f(lo) <= 0:          # even at the rigid limit the gas pressure < balance -> chest rigid
            out[k] = vmin; continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0: lo = mid
            else: hi = mid
        out[k] = 0.5 * (lo + hi)
    return out


# =============================================================================== animal
DEFAULT = dict(
    # ---- v2 parameters (identical meaning) ----
    L=13.0, mass=8000.0, rho_b=None, R=None, profile="mosasaur", hw=1.2,
    muscle_frac=0.30, P_spec=120.0, f_max=1.0,
    fin_span=2.0, fin_chord=0.8, heave=1.3, eta_3d=0.85, CL_stall=1.5,
    k_swim=1.5, form=1.25, wave_amp=4.0, Cd_n=1.0, kappa_ax=0.03,
    S_fore=1.0, S_hind=0.6, x_fore=0.22, x_hind=0.48, AR_fl=2.5, CLmax_fl=0.8, CD0_fl=0.015,
    NL=8, Ns=208, flex=0.5, flex_weights=None, E_eff=2.0e7, zeta_p=0.05,
    sigma_m=2.0e5, muscle_area_frac=0.25, beta_fin=0.0, ripple=0.3, fin_block=0.15, am_scale=1.0,
    # ---- switches ----
    lungs=False, vol_drag=False, roll_model=False, physiology=False, contour=False,
    # ---- composition (used when lungs=True) ----
    f_bone=0.12, rho_bone=1900.0, f_fat=0.05, rho_fat=930.0, rho_muscle=1060.0, rho_other=1050.0,
    mass_skew=0.0,              # >0 moves tissue mass forward (head-heavy), linear weight 1+skew*(0.5-x/L)
    # ---- lungs ----
    TLC=0.070,                  # total lung capacity, m3 per 1000 kg (i.e. 70 mL/kg)
    fill=1.0,                   # fraction of TLC inhaled before the dive
    x_lung=(0.18, 0.40),        # lung region, fraction of L from the snout
    e_lung=0.35,                # dorsal offset of the gas centroid, fraction of local half-height
    n_poly=1.0, K_cw=0.0, vmin_frac=0.15,   # polytropic index, chest stiffness (Pa), rigid limit (of TLC)
    # ---- anisotropic spine / roll (used when roll_model=True) ----
    flex_lat=1.2,               # total lateral bending range, rad (dorso-ventral range = 'flex')
    E_lat_ratio=0.5,            # lateral / dorso-ventral passive stiffness
    tau_lat_ratio=1.5,          # lateral / dorso-ventral muscle torque capacity
    flex_weights_lat=None,
    # ---- contour (used when contour=True) ----
    fin_lobe_v=0.55, fin_lobe_d=0.45, fin_sweep=35.0,   # fractions of fin span, sweep deg (hypocercal)
    fl_len_fore=1.4, fl_len_hind=0.9, fl_drop=0.15,     # adducted flipper length behind the root, m; ventral drop, m
    ripple_phase=0.0,
    # ---- passive caudal-fin lift (Phase III addition, used when fin_lift=True) ----
    fin_lift=False,             # stabilising lift of the caudal fin against crossflow at the tail
    fin_orient="vertical",      # "vertical": shark/mosasaur/ichthyosaur fin (acts in the vertical plane ~ sin^2 roll)
                                # "horizontal": cetacean flukes (~ cos^2 roll)
    CLmax_fin=1.0,
    # ---- physiology ----
    phys=None,                  # dict overriding PHYS_DEFAULT
)


class Animal:
    def __init__(self, **kw):
        p = dict(DEFAULT); p.update(kw); self.p = p
        ph = dict(PHYS_DEFAULT); ph.update(p["phys"] or {})
        sz = muscle_for_mass(p["mass"])
        if ph["vmax"] is None: ph["vmax"] = sz["vmax"]
        if ph["tau_act"] is None: ph["tau_act"] = sz["tau_act"]
        self.ph = ph
        L = p["L"]; NL = p["NL"]; Ns = p["Ns"]
        Ns = int(np.ceil(Ns / NL) * NL); self.Ns = Ns
        ds = L / Ns
        xs = (np.arange(Ns) + 0.5) * ds
        xi = xs / L
        shape = self._shape(p["profile"], xi)
        unit_vol = np.pi * shape ** 2 * ds
        lung_reg = ((xi > p["x_lung"][0]) & (xi < p["x_lung"][1])).astype(float)
        if not p["lungs"]:
            # ---------------- exactly the v2 construction ----------------
            if p["R"] is not None:
                R = p["R"]
            else:
                rho0 = p["rho_b"] if p["rho_b"] is not None else 1030.0
                R = np.sqrt(p["mass"] / rho0 / unit_vol.sum())
            r = R * shape
            vol = np.pi * r ** 2 * ds
            V = vol.sum()
            M = p["rho_b"] * V if (p["rho_b"] is not None and p["R"] is not None) else p["mass"]
            vt = vol.copy(); vg0 = np.zeros(Ns)
            rho_t = M / V
            m = rho_t * vt
            self.V_t = V; self.V_g0 = 0.0
        else:
            M = p["mass"]
            f_mus = p["muscle_frac"]; f_b = p["f_bone"]; f_f = p["f_fat"]
            f_o = 1.0 - f_mus - f_b - f_f
            rho_t = 1.0 / (f_b / p["rho_bone"] + f_mus / p["rho_muscle"] + f_f / p["rho_fat"] + f_o / p["rho_other"])
            V_t = M / rho_t
            V_g0 = p["fill"] * p["TLC"] * M / 1000.0
            vt = V_t * unit_vol / unit_vol.sum()
            vg0 = V_g0 * lung_reg * vt / max((lung_reg * vt).sum(), 1e-12)
            vol = vt + vg0
            r = np.sqrt(vol / (np.pi * ds))
            R = r.max()
            V = vol.sum()
            wgt_m = 1.0 + p["mass_skew"] * (0.5 - xi)
            m = M * vt * wgt_m / (vt * wgt_m).sum()
            self.V_t = V_t; self.V_g0 = V_g0
        self.rho_tissue = M / self.V_t
        self.M = M; self.V = V; self.R = R; self.L = L; self.r = r
        self.rho_mean = M / V
        self.h = r * np.sqrt(p["hw"]); self.w = r / np.sqrt(p["hw"])
        self.xs = xs; self.ds = ds; self.vol = vol; self.vt = vt; self.vg0 = vg0; self.m = m
        self.xcg = (m * xs).sum() / M
        self.xcb = (vol * xs).sum() / V
        self.per = 1.1 * 2 * np.pi * r * ds
        self.ma_n = p["am_scale"] * RHO * np.pi * self.w ** 2 * ds
        self.ma_ax = p["am_scale"] * p["kappa_ax"] * RHO * vol
        self.NL = NL
        if NL == 1:
            bnd = np.array([0.0, L])
        else:
            xf = (1.0 - p["fin_block"]) * L
            bnd = np.r_[np.linspace(0.0, xf, NL), L]
        self.bnd = bnd; self.lk = np.diff(bnd); self.l = L / NL
        self.link_of = np.clip(np.searchsorted(bnd, xs, side="right") - 1, 0, NL - 1).astype(np.int64)
        self.d_s = xs - bnd[self.link_of]
        # ---------------- joints: dorso-ventral (v2) and lateral ----------------
        nj = NL - 1
        xj = bnd[1:-1]
        hj = np.interp(xj, xs, self.h); wj = np.interp(xj, xs, self.w)
        lj = 0.5 * (self.lk[:-1] + self.lk[1:]) if nj > 0 else np.zeros(0)
        I_dv = np.pi * wj * hj ** 3 / 4
        self.k_pass = p["E_eff"] * I_dv / np.maximum(lj, 1e-9)
        self.c_pass = self.k_pass * p["zeta_p"]
        xij = xj / L
        wgt = (np.where(xij < 0.15, 1.0, np.where(xij < 0.55, 0.3, np.where(xij < 0.9, 1.0, 1.5)))
               if p["flex_weights"] is None else p["flex_weights"](xij))
        self.phi_max = (wgt / np.sum(wgt * lj) * p["flex"] * lj) if nj > 0 else np.zeros(0)
        # lateral: tail far more mobile than trunk (carangiform/sub-carangiform tail beat)
        wl = (np.where(xij < 0.15, 1.0, np.where(xij < 0.55, 0.4, np.where(xij < 0.9, 2.0, 2.0)))
              if p["flex_weights_lat"] is None else p["flex_weights_lat"](xij))
        self.phi_lat = (wl / np.sum(wl * lj) * p["flex_lat"] * lj) if nj > 0 else np.zeros(0)
        self.k_lat = self.k_pass * p["E_lat_ratio"]
        self.tau_max = p["sigma_m"] * p["muscle_area_frac"] * np.pi * hj * wj * 0.5 * hj
        self.tau_lat = self.tau_max * p["tau_lat_ratio"]
        Id = np.array([np.sum((m + self.ma_n)[xs > xx] * (xs[xs > xx] - xx) ** 2) for xx in xj])
        Ip = np.array([np.sum((m + self.ma_n)[xs < xx] * (xs[xs < xx] - xx) ** 2) for xx in xj])
        Id = Id * Ip / (Id + Ip) if nj > 0 else Id
        Iloc = np.array([np.sum(m[self.link_of == k + 1] * self.d_s[self.link_of == k + 1] ** 2) for k in range(nj)])
        Id = np.minimum(Id, Iloc) if nj > 0 else Id
        self.Id = Id; self.lj = lj; self.xj = xj
        self.Kp = self.tau_max / (0.06 * np.maximum(lj, 1e-9))
        self.Kd = 2 * 0.7 * np.sqrt(self.Kp * Id)
        self.k_lim = 10 * self.Kp + 10 * self.k_pass
        Tmax_est = 0.5 * RHO * 15.0 ** 2 * p["fin_span"] * p["fin_chord"] * 1.5
        arm = np.maximum(L - xj, self.l)
        self.k_lim = np.maximum(self.k_lim, 5.0 * Tmax_est * 0.2 * arm / np.maximum(self.phi_max, 1e-3))
        self.c_lim = 2 * 0.5 * np.sqrt(self.k_lim * Id)
        self.phidot_max = 2 * np.pi * p["f_max"] * np.maximum(self.phi_max, 1e-6)
        self.wgt = wgt
        # ---------------- muscle / physiology ----------------
        self.m_act = M * p["muscle_frac"] * ph["active_frac"]
        if p["physiology"]:
            self.P_aer, self.P_an, self.E_an0 = supply_params(M, self.m_act, ph)
            self.P_sup0 = ph["eta_pos"] * (self.P_aer + self.P_an)          # fresh mechanical supply
            fgrid = np.linspace(0.05, max(p["f_max"], 0.06), 200)
            pc = muscle_pcap(fgrid, ph) * self.m_act
            self.P_cap_max = pc.max(); self.f_cap_opt = fgrid[np.argmax(pc)]
            self.P_max = min(self.P_sup0, self.P_cap_max)
            pcap = lambda f: muscle_pcap(f, ph) * self.m_act
            P_top = self.P_sup0
        else:
            self.P_aer = 0.0; self.P_an = 0.0; self.E_an0 = 1.0; self.P_sup0 = 0.0
            self.P_max = M * p["muscle_frac"] * p["P_spec"]
            self.P_cap_max = self.P_max; self.f_cap_opt = p["f_max"]
            pcap = None; P_top = self.P_max
        self.Ug, self.Pg, self.Tt, self.Pt, self.Ft = build_thrust_table(
            p["fin_span"], p["fin_chord"], p["heave"], p["f_max"], P_top, p["eta_3d"], p["CL_stall"], pcap_W=pcap)
        self.s_fin = Ns - 1
        self.AR_fin = p["fin_span"] ** 2 / max(p["fin_span"] * p["fin_chord"], 1e-9)
        self.s_fore = int(np.argmin(np.abs(xs - p["x_fore"] * L)))
        self.s_hind = int(np.argmin(np.abs(xs - p["x_hind"] * L)))
        self.I_cg = np.sum(m * (xs - self.xcg) ** 2)
        # ---------------- gas tables ----------------
        self.dgrid = np.linspace(0.0, 400.0, 4001)
        if p["lungs"]:
            self.stab = gas_volume_ratio(self.dgrid, p["n_poly"], p["K_cw"],
                                         p["vmin_frac"] / max(p["fill"], 1e-6))
        else:
            self.stab = np.ones_like(self.dgrid)
        self.Sint = np.r_[0.0, np.cumsum(0.5 * (self.stab[1:] + self.stab[:-1]) * np.diff(self.dgrid))]
        nb = 201
        self.Hb = np.zeros((Ns, nb))
        for s_ in range(Ns):
            if vg0[s_] <= 0: continue
            b = self.h[s_]
            zz = np.linspace(-b, b, nb)
            sub = np.clip(0.5 - zz / (2 * b), 0, 1)
            sv = np.interp(np.maximum(-zz, 0.0), self.dgrid, self.stab)
            g = sub * sv
            # H(z) = int_z^b g dz'
            cum = np.r_[0.0, np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(zz))]
            self.Hb[s_] = cum[-1] - cum
        self.e_off = p["e_lung"] * self.h * (vg0 > 0)

    @staticmethod
    def _shape(profile, xi):
        if profile == "mosasaur":
            return np.where(xi < 0.3, (np.clip(xi, 1e-3, None) / 0.3) ** 0.5,
                            0.12 + 0.88 * np.clip((1 - xi) / 0.7, 0, 1) ** 1.3)
        if profile == "cylinder":
            return np.ones_like(xi)
        if profile == "whale":
            return np.where(xi < 0.35, np.sqrt(np.clip(1 - ((0.35 - xi) / 0.35) ** 2, 0, None)) * 0.9 + 0.1,
                            0.06 + 0.94 * np.clip((1 - xi) / 0.65, 0, 1) ** 1.5)
        if profile == "shark":
            return np.where(xi < 0.3, np.sqrt(np.clip(xi, 1e-3, None) / 0.3),
                            0.08 + 0.92 * np.clip((1 - xi) / 0.7, 0, 1) ** 1.4)
        if profile == "ichthyosaur":     # deep fusiform, max ~0.4 L, narrow stock
            return np.where(xi < 0.4, np.sqrt(np.clip(1 - ((0.4 - xi) / 0.4) ** 2, 0, None)) * 0.92 + 0.08,
                            0.05 + 0.95 * np.clip((1 - xi) / 0.6, 0, 1) ** 1.6)
        if profile == "snake":           # long, nearly uniform
            return np.where(xi < 0.05, np.sqrt(np.clip(xi, 1e-3, None) / 0.05), 1.0 - 0.6 * np.clip((xi - 0.6) / 0.4, 0, 1))
        raise ValueError(profile)

    def describe(self):
        return (f"L={self.L:.1f} m M={self.M/1e3:.2f} t V={self.V:.3f} m3 rho_mean={self.rho_mean:.1f} "
                f"rho_tissue={self.rho_tissue:.1f} Vgas0={self.V_g0*1e3:.0f} L x_cg={self.xcg:.2f} x_cb={self.xcb:.2f} "
                f"P_max={self.P_max/1e3:.0f} kW links={self.NL}")

    def pack(self):
        p = self.p; ph = self.ph
        sc = np.array([self.L, 2 * self.R, p["k_swim"], p["form"], p["wave_amp"], p["Cd_n"],
                       self.P_max, p["fin_span"], p["beta_fin"], p["ripple"],
                       p["S_fore"], p["S_hind"], p["AR_fl"], p["CLmax_fl"], p["CD0_fl"], self.l, self.M, self.ds,
                       # v3 extras (18..)
                       float(p["lungs"]), float(p["vol_drag"]), float(p["physiology"]), float(p["contour"]),
                       p["fin_lobe_v"] * p["fin_span"], p["fin_lobe_d"] * p["fin_span"], np.radians(p["fin_sweep"]),
                       p["fl_len_fore"], p["fl_len_hind"], p["fl_drop"], p["ripple_phase"],
                       ph["eta_pos"], ph["c_neg"], self.P_aer, self.P_an, self.E_an0,
                       self.dgrid[1] - self.dgrid[0], self.Hb.shape[1],
                       # 36.. passive caudal-fin lift
                       float(p["fin_lift"]), p["fin_span"] * p["fin_chord"],
                       2 * np.pi * self.AR_fin / (self.AR_fin + 2), p["CLmax_fin"],
                       1.0 if p["fin_orient"] == "horizontal" else 0.0])
        return (sc, self.link_of, self.d_s, self.m, self.vol, self.vt, self.vg0, self.h, self.w, self.per,
                self.ma_n, self.ma_ax, self.e_off, self.stab, self.Sint, self.Hb,
                self.k_pass, self.c_pass, self.phi_max, self.k_lim, self.c_lim, self.tau_max, self.Kp, self.Kd,
                self.phidot_max, self.phi_lat, self.k_lat, self.tau_lat,
                self.Ug, self.Pg, self.Tt, self.Pt, self.Ft,
                np.array([self.s_fin, self.s_fore, self.s_hind], dtype=np.int64), self.lk)


# =============================================================================== numerics
@njit(cache=True)
def _interp2(Ug, Pg, Tab, U, P):
    if U <= Ug[0]: i = 0; a = 0.0
    elif U >= Ug[-1]: i = Ug.size - 2; a = 1.0
    else:
        i = np.searchsorted(Ug, U) - 1; a = (U - Ug[i]) / (Ug[i + 1] - Ug[i])
    if P <= Pg[0]: j = 0; b = 0.0
    elif P >= Pg[-1]: j = Pg.size - 2; b = 1.0
    else:
        j = np.searchsorted(Pg, P) - 1; b = (P - Pg[j]) / (Pg[j + 1] - Pg[j])
    return ((1 - a) * (1 - b) * Tab[i, j] + a * (1 - b) * Tab[i + 1, j]
            + (1 - a) * b * Tab[i, j + 1] + a * b * Tab[i + 1, j + 1])


@njit(cache=True)
def _Gb(z, b):
    if z <= -b: return z
    if z >= b: return 0.0
    return -b + 0.5 * (z + b) - (z * z - b * b) / (4 * b)


@njit(cache=True)
def _lin(tab, dx, x):
    if x <= 0.0: return tab[0]
    k = int(x / dx)
    if k >= tab.size - 1: return tab[-1] + (tab[-1] - tab[-2]) * (x - (tab.size - 1) * dx) / dx
    a = x / dx - k
    return tab[k] * (1 - a) + tab[k + 1] * a


@njit(cache=True)
def _Hgas(Hb_s, b, z, Sint, dd):
    """gas buoyancy potential integral H(z) = int_z^b s(depth) sub(z') dz' (per unit surface gas volume)."""
    if z >= b: return 0.0
    nb = Hb_s.size
    if z > -b:
        u = (z + b) / (2 * b) * (nb - 1)
        k = int(u)
        if k >= nb - 1: return Hb_s[nb - 1]
        a = u - k
        return Hb_s[k] * (1 - a) + Hb_s[k + 1] * a
    return Hb_s[0] + _lin(Sint, dd, -z) - _lin(Sint, dd, b)


@njit(cache=True)
def rhs(y, t, n, NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n0, ma_ax0, e_off, stab, Sint, Hb,
        k_pass, c_pass, phi_max, k_lim, c_lim, tau_max, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx,
        CL_fore, passive, am_mode, gravity_on, hydro_on, thrust_on, diag, lk, roll):
    L = sc[0]; Dmax = sc[1]; k_swim = sc[2]; form = sc[3]; wave_amp = sc[4]; Cd_n = sc[5]
    P_max = sc[6]; span = sc[7]; beta = sc[8]; ripple = sc[9]
    S_fore = sc[10]; S_hind = sc[11]; AR_fl = sc[12]; CD0_fl = sc[14]
    lungs_on = sc[18] > 0; vdrag_on = sc[19] > 0; phys_on = sc[20] > 0; contour_on = sc[21] > 0
    lobe_v = sc[22]; lobe_d = sc[23]; sweep = sc[24]; fl_f = sc[25]; fl_h = sc[26]; fl_drop = sc[27]
    rph = sc[28]; eta_pos = sc[29]; c_neg = sc[30]; P_aer = sc[31]; P_an = sc[32]; E_an0 = sc[33]
    dd = sc[34]
    finl_on = sc[36] > 0; S_cf = sc[37]; CLa_cf = sc[38]; CLmx_cf = sc[39]; orient_cf = sc[40]
    cr = np.cos(roll); srl = np.sin(roll)
    Ns = m.size
    q = y[:n]; qd = y[n:2 * n]
    th = q[2:]; thd = qd[2:]
    ex = np.cos(th); ez = np.sin(th); nx = -ez; nz = ex
    Px = np.empty(NL); Pz = np.empty(NL); Vx = np.empty(NL); Vz = np.empty(NL); Cx = np.empty(NL); Cz = np.empty(NL)
    Px[0] = q[0]; Pz[0] = q[1]; Vx[0] = qd[0]; Vz[0] = qd[1]; Cx[0] = 0.0; Cz[0] = 0.0
    for i in range(1, NL):
        Px[i] = Px[i - 1] - lk[i - 1] * ex[i - 1]; Pz[i] = Pz[i - 1] - lk[i - 1] * ez[i - 1]
        Vx[i] = Vx[i - 1] - lk[i - 1] * thd[i - 1] * nx[i - 1]; Vz[i] = Vz[i - 1] - lk[i - 1] * thd[i - 1] * nz[i - 1]
        Cx[i] = Cx[i - 1] + lk[i - 1] * thd[i - 1] ** 2 * ex[i - 1]; Cz[i] = Cz[i - 1] + lk[i - 1] * thd[i - 1] ** 2 * ez[i - 1]
    Mtot = 0.0; vcx = 0.0; vcz = 0.0
    S0 = np.zeros((NL, 2, 2)); S1 = np.zeros((NL, 2, 2)); S2 = np.zeros((NL, 2, 2))
    Fl = np.zeros((NL, 2)); Ml = np.zeros(NL)
    P_drag = 0.0; P_am = 0.0; P_flip = 0.0; P_thr = 0.0; P_gas = 0.0
    KEb = 0.0; KEf = 0.0; PEg = 0.0; PEb = 0.0; PEgas = 0.0; Vgas = 0.0; Fbuoy = 0.0
    for s in range(Ns):
        i = link_of[s]; d = d_s[s]
        vx = Vx[i] - d * thd[i] * nx[i]; vz = Vz[i] - d * thd[i] * nz[i]
        vcx += m[s] * vx; vcz += m[s] * vz; Mtot += m[s]
    U = np.sqrt(vcx * vcx + vcz * vcz) / Mtot
    Re = max(U * L / 1.05e-6, 1e5)
    lg = np.log10(Re) - 2.0
    Cf = 0.075 / (lg * lg)
    min_clear = 1e9; frac_out = 0.0; zmin_c = 1e9; min_clear_v2 = 1e9
    for s in range(Ns):
        i = link_of[s]; d = d_s[s]
        xs_ = Px[i] - d * ex[i]; zs_ = Pz[i] - d * ez[i]
        vx = Vx[i] - d * thd[i] * nx[i]; vz = Vz[i] - d * thd[i] * nz[i]
        cx = Cx[i] + d * thd[i] ** 2 * ex[i]; cz = Cz[i] + d * thd[i] ** 2 * ez[i]
        b = h[s]
        if hydro_on:
            sub = 0.5 - zs_ / (2 * b)
            if sub < 0.0: sub = 0.0
            if sub > 1.0: sub = 1.0
            subd = 0.0
            if sub > 0.0 and sub < 1.0: subd = -vz / (2 * b)
        else:
            sub = 0.0; subd = 0.0
        frac_out += (1.0 - sub) / Ns
        cl_ = zs_ - b
        if cl_ < min_clear_v2: min_clear_v2 = cl_
        if contour_on:
            heff = np.sqrt((b * cr) ** 2 + (w[s] * srl) ** 2)
            cl_ = zs_ - heff * abs(nz[i])
        if cl_ < min_clear: min_clear = cl_
        if zs_ < zmin_c: zmin_c = zs_
        ve = vx * ex[i] + vz * ez[i]; vn = vx * nx[i] + vz * nz[i]
        ma = ma_ax0[s] * sub; mn = ma_n0[s] * sub
        Avx = ma * ve * ex[i] + mn * vn * nx[i]; Avz = ma * ve * ez[i] + mn * vn * nz[i]
        dd_ = thd[i] * (ma - mn)
        Arx = dd_ * (nx[i] * ve + ex[i] * vn); Arz = dd_ * (nz[i] * ve + ez[i] * vn)
        Asx = subd * (ma_ax0[s] * ve * ex[i] + ma_n0[s] * vn * nx[i])
        Asz = subd * (ma_ax0[s] * ve * ez[i] + ma_n0[s] * vn * nz[i])
        vAsv = vx * Asx + vz * Asz
        if am_mode == 0: chi = 1.0 if subd > 0 else 0.0
        elif am_mode == 1: chi = 1.0
        else: chi = 0.0
        P_am += (0.5 - chi) * vAsv
        Fx = 0.0; Fz = 0.0
        sfac_d = 1.0
        if gravity_on:
            Fz += -m[s] * 9.81 + 1025.0 * 9.81 * vt[s] * sub
            PEg += m[s] * 9.81 * zs_
            if hydro_on:
                PEb += -1025.0 * 9.81 * vt[s] * _Gb(zs_, b)
                Fbuoy += 1025.0 * 9.81 * vt[s] * sub
                if lungs_on and vg0[s] > 0:
                    # gas at a dorsal offset e_off along the body normal; local hydrostatic pressure
                    zg = zs_ + e_off[s] * nz[i] * cr
                    sg = 0.5 - zg / (2 * b)
                    if sg < 0.0: sg = 0.0
                    if sg > 1.0: sg = 1.0
                    dg = -zg
                    if dg < 0.0: dg = 0.0
                    sv = _lin(stab, dd, dg)
                    Vg = vg0[s] * sv
                    Vgas += Vg
                    Fg = 1025.0 * 9.81 * Vg * sg
                    Fbuoy += Fg
                    Fz += Fg
                    # couple of the offset force about the station: (e n) x (0, Fg)
                    Ml[i] += e_off[s] * cr * nx[i] * Fg
                    PEgas += 1025.0 * 9.81 * vg0[s] * _Hgas(Hb[s], b, zg, Sint, dd)
                    # p dV power done by the gas (information only): -P dV/dt with dV/dt = vg0 s'(d) * dd/dt
                    sv2 = _lin(stab, dd, dg + 0.01)
                    vgz = vz + e_off[s] * cr * (-thd[i]) * ez[i]       # d zg/dt
                    if dg > 0:
                        P_gas += (101325.0 + 1025.0 * 9.81 * dg) * vg0[s] * (sv2 - sv) / 0.01 * (-vgz)
                    if vdrag_on:
                        sfac_d = np.sqrt((vt[s] + Vg) / (vt[s] + vg0[s]))
        if hydro_on and sub > 0:
            depth = -zs_
            if depth < 0: depth = 0.0
            wave = 1.0 + wave_amp * np.exp(-depth / Dmax)
            fa = -0.5 * 1025.0 * Cf * form * k_swim * per[s] * sfac_d * wave * sub * abs(ve) * ve
            fn = -0.5 * 1025.0 * Cd_n * (2 * w[s] * sfac_d * sc[17]) * sub * abs(vn) * vn
            dfx = fa * ex[i] + fn * nx[i]; dfz = fa * ez[i] + fn * nz[i]
            Fx += dfx; Fz += dfz; P_drag += dfx * vx + dfz * vz
            if finl_on and s == sidx[0]:
                # passive lift of the caudal fin opposing the crossflow at the tail (quasi-steady, finite span)
                U2 = vx * vx + vz * vz
                if U2 > 1e-6:
                    Uc = np.sqrt(U2); ux = vx / Uc; uz = vz / Uc
                    CLc = -CLa_cf * vn / Uc
                    if ve < 0: CLc = -CLc
                    if CLc > CLmx_cf: CLc = CLmx_cf
                    if CLc < -CLmx_cf: CLc = -CLmx_cf
                    gor = cr * cr if orient_cf > 0.5 else srl * srl
                    qc = 0.5 * 1025.0 * U2 * S_cf * sub * gor
                    ARc = CLa_cf / (2 * np.pi - CLa_cf) * 2.0
                    CDi = CLc * CLc / (np.pi * ARc * 0.9)
                    Lx = -uz * qc * CLc - ux * qc * CDi; Lz = ux * qc * CLc - uz * qc * CDi
                    Fx += Lx; Fz += Lz; P_drag += Lx * vx + Lz * vz
        if contour_on and (s == sidx[1] or s == sidx[2]):
            # adducted flipper: tip lies behind the root along the body and slightly ventral
            lf = fl_f if s == sidx[1] else fl_h
            hf = np.sqrt((b * cr) ** 2 + (w[s] * srl) ** 2) + fl_drop
            ztip1 = zs_ - lf * ez[i] - hf * nz[i]
            ztip2 = zs_ - lf * ez[i] + hf * nz[i]
            zt = min(ztip1, ztip2)
            if zt < min_clear: min_clear = zt
        if hydro_on and (s == sidx[1] or s == sidx[2]) and sub > 0:
            Uf = np.sqrt(vx * vx + vz * vz)
            if Uf > 1e-6:
                S = S_fore if s == sidx[1] else S_hind
                CL = CL_fore * cr if s == sidx[1] else 0.0
                qf = 0.5 * 1025.0 * Uf * Uf * S * sub
                ux = vx / Uf; uz = vz / Uf
                Lx = -uz * qf * CL; Lz = ux * qf * CL
                CLt = CL_fore if s == sidx[1] else 0.0
                CD = CD0_fl + CLt * CLt / (np.pi * AR_fl * 0.8)
                Dx = -ux * qf * CD; Dz = -uz * qf * CD
                Fx += Lx + Dx; Fz += Lz + Dz; P_flip += (Lx + Dx) * vx + (Lz + Dz) * vz
        KEb += 0.5 * m[s] * (vx * vx + vz * vz)
        KEf += 0.5 * (vx * Avx + vz * Avz)
        Mxx = m[s] + ma * ex[i] * ex[i] + mn * nx[i] * nx[i]
        Mxz = ma * ex[i] * ez[i] + mn * nx[i] * nz[i]
        Mzz = m[s] + ma * ez[i] * ez[i] + mn * nz[i] * nz[i]
        S0[i, 0, 0] += Mxx; S0[i, 0, 1] += Mxz; S0[i, 1, 0] += Mxz; S0[i, 1, 1] += Mzz
        S1[i, 0, 0] += d * Mxx; S1[i, 0, 1] += d * Mxz; S1[i, 1, 0] += d * Mxz; S1[i, 1, 1] += d * Mzz
        S2[i, 0, 0] += d * d * Mxx; S2[i, 0, 1] += d * d * Mxz; S2[i, 1, 0] += d * d * Mxz; S2[i, 1, 1] += d * d * Mzz
        fx = Fx - (Mxx * cx + Mxz * cz) - Arx - chi * Asx
        fz = Fz - (Mxz * cx + Mzz * cz) - Arz - chi * Asz
        Fl[i, 0] += fx; Fl[i, 1] += fz
        Ml[i] += -d * (fx * nx[i] + fz * nz[i])
        Ml[i] += -(vx * Avz - vz * Avx)
    # ---- contour: hypocercal fin lobes at the tail tip ----
    if contour_on:
        i = NL - 1
        ztail = Pz[i] - lk[i] * ez[i]
        bx = -ez[i]   # backward unit vector z-component is -ez
        zv = ztail + lobe_v * cr * (-nz[i] * np.cos(sweep)) + lobe_v * np.sin(sweep) * bx
        zdl = ztail + lobe_d * cr * (nz[i] * np.cos(sweep)) + lobe_d * np.sin(sweep) * bx
        if zv < min_clear: min_clear = zv
        if zdl < min_clear: min_clear = zdl
    T = 0.0; f_tb = 0.0; P_fin = 0.0
    nj = NL - 1
    tau = np.zeros(max(nj, 1)); P_act = 0.0; P_pd = 0.0; PEel = 0.0; P_neg = 0.0
    for k in range(nj):
        phi = th[k + 1] - th[k]; phid = thd[k + 1] - thd[k]
        tp = -k_pass[k] * phi - c_pass[k] * phid
        PEel += 0.5 * k_pass[k] * phi * phi
        ex_ = abs(phi) - phi_max[k]
        if ex_ > 0:
            sgn = 1.0 if phi > 0 else -1.0
            tp += -k_lim[k] * ex_ * sgn - c_lim[k] * phid
            PEel += 0.5 * k_lim[k] * ex_ * ex_
            P_pd += -c_lim[k] * phid * phid
        P_pd += -c_pass[k] * phid * phid
        ta = 0.0
        if passive == 0:
            ta = Kp[k] * (phi_ref[k] - phi) - Kd[k] * phid
            if ta > tau_max[k]: ta = tau_max[k]
            if ta < -tau_max[k]: ta = -tau_max[k]
        tau[k] = ta
        diag[30 + k] = tp
    # muscle supply (physiology) or constant power (v2)
    Psup = P_max
    if phys_on:
        frac = 1.0 - y[2 * n + 8] / E_an0
        if frac < 0.0: frac = 0.0
        Psup = eta_pos * (P_aer + P_an * frac)
    Ppos = 0.0
    for k in range(nj):
        phid = thd[k + 1] - thd[k]
        pw = tau[k] * phid
        if pw > 0: Ppos += pw
    if Ppos > Psup and Ppos > 0:
        r_ = Psup / Ppos
        for k in range(nj):
            if tau[k] * (thd[k + 1] - thd[k]) > 0: tau[k] *= r_
        Ppos = Psup
    for k in range(nj):
        phid = thd[k + 1] - thd[k]
        P_act += tau[k] * phid
        if tau[k] * phid < 0: P_neg += -tau[k] * phid
    if thrust_on:
        s = sidx[0]; i = link_of[s]; d = d_s[s]
        zf = Pz[i] - d * ez[i]
        vx = Vx[i] - d * thd[i] * nx[i]; vz = Vz[i] - d * thd[i] * nz[i]
        Ufin = vx * ex[i] + vz * ez[i]
        Pav = Psup - Ppos
        if Pav < 0: Pav = 0.0
        vent = -zf / (0.5 * span + 0.3)
        if vent < 0: vent = 0.0
        if vent > 1: vent = 1.0
        Tm = _interp2(Ug, Pg, Tt, Ufin, Pav)
        f_tb = _interp2(Ug, Pg, Ft, Ufin, Pav)
        P_fin = _interp2(Ug, Pg, Pt, Ufin, Pav) * vent
        T = Tm * vent * (1.0 + ripple * np.cos(4 * np.pi * f_tb * t + rph))
        ux = ex[NL - 1]; uz = ez[NL - 1]
        be = beta * cr
        cb = np.cos(be); sb = np.sin(be)
        tx = T * (cb * ux + sb * uz); tz = T * (cb * uz - sb * ux)
        Fl[i, 0] += tx; Fl[i, 1] += tz
        Ml[i] += -d * (tx * nx[i] + tz * nz[i])
        P_thr = tx * vx + tz * vz
    Mm = np.zeros((n, n)); Q = np.zeros(n)
    for i in range(NL):
        Mm[0, 0] += S0[i, 0, 0]; Mm[0, 1] += S0[i, 0, 1]; Mm[1, 0] += S0[i, 1, 0]; Mm[1, 1] += S0[i, 1, 1]
        own0 = -(S1[i, 0, 0] * nx[i] + S1[i, 0, 1] * nz[i]); own1 = -(S1[i, 1, 0] * nx[i] + S1[i, 1, 1] * nz[i])
        Mm[0, 2 + i] += own0; Mm[1, 2 + i] += own1
        Mm[2 + i, 2 + i] += (nx[i] * (S2[i, 0, 0] * nx[i] + S2[i, 0, 1] * nz[i])
                              + nz[i] * (S2[i, 1, 0] * nx[i] + S2[i, 1, 1] * nz[i]))
        for a in range(i):
            uax = -lk[a] * nx[a]; uaz = -lk[a] * nz[a]
            s0x = S0[i, 0, 0] * uax + S0[i, 0, 1] * uaz; s0z = S0[i, 1, 0] * uax + S0[i, 1, 1] * uaz
            Mm[0, 2 + a] += s0x; Mm[1, 2 + a] += s0z
            Mm[2 + a, 2 + i] += uax * own0 + uaz * own1
            for bb in range(i):
                ubx = -lk[bb] * nx[bb]; ubz = -lk[bb] * nz[bb]
                Mm[2 + a, 2 + bb] += ubx * s0x + ubz * s0z
    for a in range(n):
        for bb in range(a):
            Mm[a, bb] = Mm[bb, a]
    Fsum_x = 0.0; Fsum_z = 0.0
    for i in range(NL - 1, -1, -1):
        Q[2 + i] += Ml[i] + (-lk[i] * nx[i]) * Fsum_x + (-lk[i] * nz[i]) * Fsum_z
        Fsum_x += Fl[i, 0]; Fsum_z += Fl[i, 1]
    Q[0] += Fsum_x; Q[1] += Fsum_z
    for k in range(nj):
        tt = tau[k] + diag[30 + k]
        Q[2 + k + 1] += tt; Q[2 + k] -= tt
    qdd = np.linalg.solve(Mm, Q)
    dy = np.zeros(y.size)
    dy[:n] = qd; dy[n:2 * n] = qdd
    Pmech = P_fin + Ppos
    dy[2 * n + 0] = P_thr
    dy[2 * n + 1] = P_drag
    dy[2 * n + 2] = P_flip
    dy[2 * n + 3] = P_act
    dy[2 * n + 4] = P_pd
    dy[2 * n + 5] = P_am
    dy[2 * n + 6] = Pmech
    dy[2 * n + 7] = P_neg
    Pmet = Pmech / eta_pos + c_neg * P_neg / eta_pos
    Pan = Pmet - P_aer
    if Pan < 0: Pan = 0.0
    if not phys_on: Pan = 0.0
    dy[2 * n + 8] = Pan
    dy[2 * n + 9] = Pmet
    dy[2 * n + 10] = P_gas
    diag[0] = KEb; diag[1] = KEf; diag[2] = PEg; diag[3] = PEb; diag[4] = PEel
    diag[5] = min_clear; diag[6] = frac_out; diag[7] = T; diag[8] = U; diag[9] = Ppos
    diag[10] = P_fin; diag[11] = f_tb; diag[12] = zmin_c
    diag[13] = PEgas; diag[14] = Vgas; diag[15] = Fbuoy; diag[16] = Psup; diag[17] = min_clear_v2
    diag[18] = roll
    return dy


NDIAG = 19


@njit(cache=True)
def run(y0, NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n0, ma_ax0, e_off, stab, Sint, Hb,
        k_pass, c_pass, phi_max, k_lim, c_lim, tau_max, Kp, Kd, phidot_max, phi_lat, k_lat, tau_lat,
        Ug, Pg, Tt, Pt, Ft, sidx, lk, cp, dt, tmax, rec_every, am_mode, gravity_on, hydro_on, thrust_on,
        xcg_idx_link, t_head_exit0, roll_on):
    """cp: 0 gam1 1 gam2 2 d_switch 3 use_flip 4 Kp_att 5 Kd_att 6 use_body_steer 7 Kc_body
     8 curv_amp 9 curv_mode 10 curv_t0 11 curv_ramp 12 passive 13 flip_after_exit 14 gam_post 15 attitude_on
     16 curv_dur 17 roll_target(rad) 18 roll_depth(m; roll starts when head shallower) 19 roll_rate(rad/s)
     20 roll_back(0/1: return to upright after head exit)"""
    n = NL + 2
    nj = NL - 1
    y = y0.copy()
    nsteps = int(tmax / dt)
    nrec = nsteps // rec_every + 2
    R = np.zeros((nrec, 2 + 2 * (NL + 1) + NDIAG + NW))
    phi_ref = np.zeros(max(nj, 1))
    for k in range(nj):
        phi_ref[k] = y[2 + k + 1] - y[2 + k]
    diag = np.zeros(30 + max(nj, 1))
    out = np.zeros(32)
    out[0] = -1.0; out[1] = -1e9; out[2] = 0.0; out[3] = -1e9; out[6] = -1.0; out[9] = -1e9; out[15] = -1e9
    t_exit = t_head_exit0
    x_air0 = 0.0; airborne = False
    ir = 0
    t = 0.0
    CL = 0.0
    roll = 0.0
    pm = phi_max.copy(); kp_ = k_pass.copy(); cpp = k_pass.copy(); tm = tau_max.copy(); pdm = phidot_max.copy()
    zeta = 0.0
    if nj > 0 and k_pass[0] > 0:
        zeta = 0.05
    for step in range(nsteps):
        th = y[2:n]; thd = y[n + 2:2 * n]
        head_z = y[1]
        if t_exit < 0 and head_z >= 0:
            t_exit = t
            vh = np.sqrt(y[n] ** 2 + y[n + 1] ** 2)
            out[0] = vh; out[6] = t; out[7] = th[xcg_idx_link]; out[8] = y[2 * n + 6]
            out[16] = y[2 * n + 8]
        before = t_exit < 0
        # ---------------- roll (rate limited, quasi-3D) ----------------
        if roll_on > 0:
            rt = 0.0
            if -head_z < cp[18] or not before:
                rt = cp[17]
            if (not before) and cp[20] > 0:
                rt = 0.0
            dr = rt - roll
            mxr = cp[19] * dt
            if dr > mxr: dr = mxr
            if dr < -mxr: dr = -mxr
            roll += dr
            c2 = np.cos(roll) ** 2; s2 = np.sin(roll) ** 2
            for k in range(nj):
                pm[k] = np.sqrt(phi_max[k] ** 2 * c2 + phi_lat[k] ** 2 * s2)
                kp_[k] = k_pass[k] * c2 + k_lat[k] * s2
                cpp[k] = kp_[k] * (c_pass[k] / max(k_pass[k], 1e-12))
                tm[k] = tau_max[k] * c2 + tau_lat[k] * s2
                pdm[k] = phidot_max[k] * pm[k] / max(phi_max[k], 1e-9)
        else:
            for k in range(nj):
                cpp[k] = c_pass[k]
        thr = th[xcg_idx_link]; thrd = thd[xcg_idx_link]
        gcmd = cp[0] if (-head_z > cp[2]) else cp[1]
        CL = 0.0
        if cp[15] > 0 and before and cp[3] > 0:
            CL = cp[4] * (gcmd - thr) - cp[5] * thrd
        if (not before) and cp[13] > 0 and cp[3] > 0:
            CL = cp[4] * (cp[14] - thr) - cp[5] * thrd
        if CL > sc[13]: CL = sc[13]
        if CL < -sc[13]: CL = -sc[13]
        for k in range(nj):
            tgt = 0.0
            if cp[15] > 0 and before and cp[6] > 0:
                e_ = cp[7] * (gcmd - thr) - 0.3 * cp[7] * thrd
                if e_ > 1: e_ = 1.0
                if e_ < -1: e_ = -1.0
                tgt = e_ * pm[k]
            if (not before) and cp[8] != 0.0:
                xi = (k + 1.0) / NL
                sh = 1.0
                if cp[9] == 1 and xi < 0.5: sh = 0.0
                if cp[9] == 2 and xi > 0.5: sh = 0.0
                tt = t - t_exit - cp[10]
                ramp = 0.0
                if tt > 0:
                    ramp = tt / max(cp[11], 1e-3)
                    if ramp > 1: ramp = 1.0
                if cp[16] > 0 and tt > cp[16]:
                    ramp = 0.0
                tgt = cp[8] * pm[k] * sh * ramp
            dlt = tgt - phi_ref[k]
            mx = pdm[k] * dt
            if dlt > mx: dlt = mx
            if dlt < -mx: dlt = -mx
            phi_ref[k] += dlt
        k1 = rhs(y, t, n, NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n0, ma_ax0, e_off, stab, Sint, Hb,
                 kp_, cpp, pm, k_lim, c_lim, tm, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, CL, cp[12], am_mode,
                 gravity_on, hydro_on, thrust_on, diag, lk, roll)
        if step % rec_every == 0 and ir < nrec:
            R[ir, 0] = t; R[ir, 1] = CL
            px = y[0]; pz = y[1]
            R[ir, 2] = px; R[ir, 3] = pz
            for i in range(NL):
                px -= lk[i] * np.cos(th[i]); pz -= lk[i] * np.sin(th[i])
                R[ir, 4 + 2 * i] = px; R[ir, 5 + 2 * i] = pz
            base = 2 + 2 * (NL + 1)
            for kk in range(NDIAG):
                R[ir, base + kk] = diag[kk]
            for kk in range(NW):
                R[ir, base + NDIAG + kk] = y[2 * n + kk]
            ir += 1
        clear = diag[5]; fout = diag[6]
        if clear > out[1]:
            out[1] = clear; out[12] = y[2 * n + 6]; out[13] = t; out[17] = y[2 * n + 9]
        if out[14] == 0.0 and clear > 0:
            out[14] = y[2 * n + 6]
        if diag[17] > out[15]: out[15] = diag[17]
        if diag[12] > out[9]: out[9] = diag[12]
        if fout > out[2]: out[2] = fout
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, n, NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n0,
                 ma_ax0, e_off, stab, Sint, Hb, kp_, cpp, pm, k_lim, c_lim, tm, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt,
                 Ft, sidx, CL, cp[12], am_mode, gravity_on, hydro_on, thrust_on, diag, lk, roll)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, n, NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n0,
                 ma_ax0, e_off, stab, Sint, Hb, kp_, cpp, pm, k_lim, c_lim, tm, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt,
                 Ft, sidx, CL, cp[12], am_mode, gravity_on, hydro_on, thrust_on, diag, lk, roll)
        k4 = rhs(y + dt * k3, t + dt, n, NL, sc, link_of, d_s, m, vol, vt, vg0, h, w, per, ma_n0, ma_ax0, e_off,
                 stab, Sint, Hb, kp_, cpp, pm, k_lim, c_lim, tm, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, CL,
                 cp[12], am_mode, gravity_on, hydro_on, thrust_on, diag, lk, roll)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        if clear > 0:
            if not airborne:
                airborne = True
                x_air0 = y[0]
            out[4] += dt
            out[5] = y[0] - x_air0
        else:
            airborne = False
        if (not before) and y[1] < -0.9 * sc[0] and y[n + 1] < 0:
            break
        if before and t > tmax * 0.98:
            break
    out[10] = t
    out[11] = ir
    out[18] = y[2 * n + 8]
    return y, R[:ir], out


# =============================================================================== python driver
def cg_of(an, y):
    NL = an.NL; th = y[2:NL + 2]
    Px = np.empty(NL); Pz = np.empty(NL)
    Px[0], Pz[0] = y[0], y[1]
    for i in range(1, NL):
        Px[i] = Px[i - 1] - an.lk[i - 1] * np.cos(th[i - 1]); Pz[i] = Pz[i - 1] - an.lk[i - 1] * np.sin(th[i - 1])
    i = an.link_of; d = an.d_s
    xs = Px[i] - d * np.cos(th[i]); zs = Pz[i] - d * np.sin(th[i])
    return (an.m * xs).sum() / an.M, (an.m * zs).sum() / an.M, xs, zs


def net_buoyancy(an, depth):
    """static net upward force (N) of the straight, fully submerged animal with its gas centroid at 'depth'."""
    s = np.interp(depth, an.dgrid, an.stab)
    return RHO * G * (an.V_t + an.V_g0 * s) - an.M * G


def approach_1d(an, gam, dist, v0=2.0, dt=0.01, E_an_used0=0.0, start_depth=None):
    """straight deep-water run-up along a line at angle gam ending 'dist' metres below... returns
    (v, E_mech, t, E_an_used, E_met).  Depth-dependent gas buoyancy and the anaerobic reservoir are
    integrated when the corresponding switches are on."""
    p = an.p; ph = an.ph
    sinG = np.sin(gam)
    ma = an.ma_ax.sum()
    v = v0; s = 0.0; E = 0.0; t = 0.0; Ean = E_an_used0; Emet = 0.0
    phys = p["physiology"]
    d0 = start_depth if start_depth is not None else dist * sinG
    while s < dist and t < 300:
        depth = max(d0 - s * sinG, 0.0) + 2.0 * an.L * sinG
        Re = max(v * an.L / NU, 1e5); Cf = 0.075 / (np.log10(Re) - 2) ** 2
        D = 0.5 * RHO * Cf * p["form"] * p["k_swim"] * an.per.sum() * v * v \
            + 0.5 * RHO * v * v * (p["S_fore"] + p["S_hind"]) * p["CD0_fl"]
        if phys:
            frac = max(1.0 - Ean / an.E_an0, 0.0)
            Psup = ph["eta_pos"] * (an.P_aer + an.P_an * frac)
        else:
            Psup = an.P_max
        T = _interp_rowcol(an, v, Psup, an.Tt)
        Pu = _interp_rowcol(an, v, Psup, an.Pt)
        Bnet = net_buoyancy(an, depth) if p["lungs"] else (RHO * an.V - an.M) * G
        a = (T - D + Bnet * sinG) / (an.M + ma)
        v = max(v + a * dt, 0.05); s += v * dt; E += Pu * dt; t += dt
        Pmet = Pu / ph["eta_pos"]
        Emet += Pmet * dt
        if phys:
            Ean += max(Pmet - an.P_aer, 0.0) * dt
    return v, E, t, Ean, Emet


def _interp_rowcol(an, U, P, Tab):
    return _interp2(an.Ug, an.Pg, Tab, float(U), float(P))


CTRL_DEFAULT = dict(gam1=90.0, gam2=None, d_switch=0.0, use_flip=1, Kp_att=4.0, Kd_att=2.0,
                    use_body_steer=0, Kc_body=3.0, curv_amp=0.0, curv_mode=0, curv_t0=0.0, curv_ramp=0.4,
                    passive=0, flip_after_exit=0, gam_post=None, attitude_on=1, curv_dur=0.0,
                    roll=0.0, roll_depth=0.0, roll_rate=90.0, roll_back=0,
                    t_prep=0.0)          # s spent at depth before the burst (O2 budget, physiology only)


def o2_prelude(an, t_prep, MR_dive=None):
    """anaerobic debt incurred before the burst if the O2 stores are exhausted during t_prep (s).
    Stores: lung (fill x TLC, 21 % O2, 70 % extractable), blood and muscle (per-kg ranges in phys)."""
    ph = an.ph
    if MR_dive is None: MR_dive = ph.get("MR_dive", 0.5)
    lungO2 = an.V_g0 * 1e6 * 0.21 * 0.7                      # mL O2
    bloodO2 = ph.get("blood_O2", 6.0) * an.M                  # mL O2 (per kg body)
    muscO2 = ph.get("musc_O2", 1.0) * an.M
    store = lungO2 + bloodO2 + muscO2
    use = MR_dive * an.M * t_prep / 60.0
    deficit = max(use - store, 0.0) * ph["J_per_mlO2"]       # J metabolic -> paid anaerobically
    return dict(store_mL=store, lung_mL=lungO2, blood_mL=bloodO2, musc_mL=muscO2, use_mL=use, deficit_J=deficit)


def simulate(an, ctrl=None, runup=80.0, v0=2.0, dt=1e-3, tmax=12.0, rec_every=20, am_mode=0,
             gravity_on=1, hydro_on=1, thrust_on=1, start_dist=None, y0=None):
    c = dict(CTRL_DEFAULT); c.update(ctrl or {})
    if c["gam2"] is None: c["gam2"] = c["gam1"]
    if c["gam_post"] is None: c["gam_post"] = c["gam2"]
    cp = np.array([np.radians(c["gam1"]), np.radians(c["gam2"]), c["d_switch"], c["use_flip"], c["Kp_att"],
                   c["Kd_att"], c["use_body_steer"], c["Kc_body"], c["curv_amp"], c["curv_mode"], c["curv_t0"],
                   c["curv_ramp"], c["passive"], c["flip_after_exit"], np.radians(c["gam_post"]),
                   c["attitude_on"], c["curv_dur"], np.radians(c["roll"]), c["roll_depth"],
                   np.radians(c["roll_rate"]), c["roll_back"]], dtype=np.float64)
    NL = an.NL; n = NL + 2
    gam = np.radians(c["gam1"])
    E0 = 0.0; Ean0 = 0.0; Emet0 = 0.0; t_run = 0.0
    pre_o2 = None
    if an.p["physiology"] and c["t_prep"] > 0:
        pre_o2 = o2_prelude(an, c["t_prep"])
        Ean0 = pre_o2["deficit_J"]
    if y0 is None:
        sd = start_dist if start_dist is not None else min(runup, 2.0 * an.L)
        pre = runup - sd
        if pre > 0:
            v, E0, t_run, Ean0, Emet0 = approach_1d(an, gam, pre, v0, E_an_used0=Ean0)
        else:
            v = v0
        y0 = np.zeros(2 * n + NW)
        y0[0] = -sd * np.cos(gam); y0[1] = -sd * np.sin(gam)
        y0[2:n] = gam
        y0[n] = v * np.cos(gam); y0[n + 1] = v * np.sin(gam)
        y0[2 * n + 8] = Ean0
    i_cg = int(np.clip(np.searchsorted(an.bnd, an.xcg, side='right') - 1, 0, NL - 1))
    args = an.pack()
    roll_on = 1 if (an.p["roll_model"] and NL > 1) else 0
    y, R, out = run(y0, NL, *args, cp, dt, tmax, rec_every, am_mode, gravity_on, hydro_on, thrust_on, i_cg, -1.0,
                    roll_on)
    res = dict(v_head_exit=out[0], max_clear=out[1], max_frac_out=out[2], airborne_time=out[4],
               airborne_dist=out[5], t_head_exit=out[6], pitch_exit=np.degrees(out[7]),
               E_muscle_runup=E0, E_muscle_full=y[2 * n + 6], max_clear_centre=out[9], t_end=out[10],
               E_at_maxclear=E0 + out[12], t_maxclear=out[13],
               E_at_fullexit=(E0 + out[14]) if out[14] > 0 else np.nan,
               max_clear_v2crit=out[15], E_an_used_exit=out[16], E_met_at_maxclear=Emet0 + out[17],
               E_an_used_end=out[18], t_runup=t_run, E_an0=an.E_an0)
    res["E_muscle_total"] = E0 + res["E_muscle_full"]
    res["R"] = R; res["y"] = y; res["NL"] = NL; res["ctrl"] = c; res["o2"] = pre_o2
    return res


def unpack_record(an, R):
    NL = an.NL
    t = R[:, 0]; CL = R[:, 1]
    pts = R[:, 2:2 + 2 * (NL + 1)].reshape(len(t), NL + 1, 2)
    base = 2 + 2 * (NL + 1)
    d = R[:, base:base + NDIAG]
    W = R[:, base + NDIAG:base + NDIAG + NW]
    names = ["KEb", "KEf", "PEg", "PEb", "PEel", "clear", "frac_out", "T", "U", "Pbend", "Pfin", "f", "zmin",
             "PEgas", "Vgas", "Fbuoy", "Psup", "clear_v2", "roll"]
    D = {k: d[:, i] for i, k in enumerate(names)}
    wn = ["W_thrust", "W_drag", "W_flip", "W_act", "W_passdamp", "W_am", "E_muscle", "W_neg", "E_an", "E_met", "W_gas"]
    for i, k in enumerate(wn): D[k] = W[:, i]
    D["t"] = t; D["CL"] = CL; D["pts"] = pts
    return D


# event criteria (Phase III): several independent definitions
CRITERIA = ["голова вышла", ">40% длины над водой", ">80% длины над водой", "полный выход контура", "отрыв с зазором ≥0.1L"]


def criteria(res, L):
    f = res["max_frac_out"]; c = res["max_clear"]
    return dict(head=bool(res["v_head_exit"] > 0), gt40=bool(f > 0.4), gt80=bool(f > 0.8),
                full=bool(c > 0), margin=bool(c >= 0.1 * L))


def classify(res, L):
    f = res["max_frac_out"]; c = res["max_clear"]
    if c > 0.1 * L: return 4
    if c > 0: return 3
    if f >= 0.8: return 2
    if f >= 0.3: return 1
    return 0


REGIMES = ["только голова", "частичный выход", "почти полный", "полный отрыв", "отрыв с запасом ≥0.1L"]
