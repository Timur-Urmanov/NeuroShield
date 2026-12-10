"""
flex.py -- multibody (articulated) model of a swimming animal leaving the water.

2D vertical plane. The body is a chain of NL rigid links (NL=1 -> rigid body) carrying Ns
hydrodynamic 'stations' (strip theory). Generalised coordinates q = [x0, z0, th_1..th_NL]
(snout position, absolute link angles). Equations of motion are the Newton-Euler/Kirchhoff
equations of every station projected on q (equivalent to Lagrange's equations with the
fluid kinetic energy T_f = sum 1/2 v_s^T A_s v_s):

    M(q,sub) qdd = Q_ext + Q_joint - sum J_s^T[(m_s + A_s) c_s + Adot_rot v_s + chi*Adot_sub v_s]
                   - sum G_s^T (v_s x A_s v_s)                  (Munk moment)

Added-mass changes due to submergence (Adot_sub) are treated *dissipatively*:
chi = 1 when a station enters the water (momentum given to the fluid, von Karman type),
chi = 0 when it leaves (the fluid momentum of the exiting part is left behind, not returned).
With this choice  dE/dt = P_nonconservative - 1/2 |v^T Adot_sub v| <= P_nc  (see verify_body.py);
am_mode=1 gives the 'naive momentum' form (chi=1 always) that creates energy on exit,
am_mode=2 the 'mass-only' form (chi=0 always) that creates energy on entry.

Forces: gravity, station buoyancy (conservative smoothed waterline), skin-friction drag
(ITTC-57 * form * swimming augmentation * near-surface wave factor), cross-flow drag,
tail-fin thrust (table from the vortex method, muscle-power and tail-beat-frequency limited,
stall capped, ventilation near the surface, thrust ripple at 2f from the lateral tail beat),
fore-flipper hydrofoil lift (optional) with induced + profile drag.
Joints: passive spring/damper (vertebral column + tissue), anatomical end stops,
active muscle torque (PD on a rate-limited commanded angle, torque-limited),
muscle power shared between bending and tail beat (total <= P_max).
All energy flows are integrated inside the RK4 step for an exact ledger.
"""
import numpy as np, json, os
from numba import njit

RHO, G, NU = 1025.0, 9.81, 1.05e-6
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- thrust table
def fin_table(path=None):
    path = path or os.path.join(HERE, "..", "baseline_v1", "fin_table.json")
    T = json.load(open(path))
    return (np.array([r["k"] for r in T]), np.array([r["CT"] for r in T]),
            np.array([r["CP"] for r in T]), np.array([r["CLmax"] for r in T]))


def build_thrust_table(span, chord, heave, f_max, P_max, eta_3d=0.85, CL_stall=1.5,
                       nU=160, nP=41, Umax=30.0):
    """T(U,P): best thrust over tail-beat frequency f<=f_max subject to mechanical power P.
    Same physics as the baseline model (amplitude reduction ~ linear T-P scaling)."""
    K, CT_, CP_, CL_ = fin_table()
    S = span * chord; AR = span ** 2 / S; f3d = AR / (AR + 2)
    Ug = np.linspace(0.2, Umax, nU)
    Pg = np.linspace(0.0, max(P_max, 1.0), nP)
    Tt = np.zeros((nU, nP)); Pt = np.zeros((nU, nP)); Ft = np.zeros((nU, nP))
    fs = np.linspace(0.05, f_max, 40)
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
            sc = np.where(P > Pa, Pa / np.maximum(P, 1e-12), 1.0)
            Tj = T * sc; b = np.argmax(Tj)
            Tt[i, j] = Tj[b]; Pt[i, j] = P[b] * sc[b]; Ft[i, j] = fs[b]
    return Ug, Pg, Tt, Pt, Ft


# ----------------------------------------------------------------------------- animal
DEFAULT = dict(
    L=13.0, mass=8000.0, rho_b=None,           # give mass (rho from geometry) or rho_b (mass from geometry)
    R=None,                                    # equivalent max radius; None -> from mass & rho_b=1030
    profile="mosasaur", hw=1.2,                # h/w aspect of cross-section
    lung_frac=0.0,                             # air volume fraction located at 0.18-0.38 L
    muscle_frac=0.30, P_spec=120.0, f_max=1.0,
    fin_span=2.0, fin_chord=0.8, heave=1.3, eta_3d=0.85, CL_stall=1.5,
    k_swim=1.5, form=1.25, wave_amp=4.0, Cd_n=1.0, kappa_ax=0.03,
    S_fore=1.0, S_hind=0.6, x_fore=0.22, x_hind=0.48, AR_fl=2.5, CLmax_fl=0.8, CD0_fl=0.015,
    NL=8, Ns=208,
    flex=0.5,                                  # total anatomically allowed dorso-ventral bend, rad
    flex_weights=None,
    E_eff=2.0e7,                               # effective dorso-ventral modulus of the column+tissue, Pa (>= buckling threshold, see verify)
    zeta_p=0.05,                               # passive damping time constant, s (c = k*zeta_p)
    sigma_m=2.0e5, muscle_area_frac=0.25,      # muscle stress (Pa), muscle fraction of section per side
    beta_fin=0.0, ripple=0.3, fin_block=0.15, am_scale=1.0,
)


class Animal:
    def __init__(self, **kw):
        p = dict(DEFAULT); p.update(kw); self.p = p
        L = p["L"]; NL = p["NL"]; Ns = p["Ns"]
        Ns = int(np.ceil(Ns / NL) * NL); self.Ns = Ns
        ds = L / Ns
        xs = (np.arange(Ns) + 0.5) * ds
        xi = xs / L
        if p["profile"] == "mosasaur":
            shape = np.where(xi < 0.3, (np.clip(xi, 1e-3, None) / 0.3) ** 0.5,
                             0.12 + 0.88 * np.clip((1 - xi) / 0.7, 0, 1) ** 1.3)
        elif p["profile"] == "cylinder":
            shape = np.ones_like(xi)
        elif p["profile"] == "whale":      # fusiform, max at ~0.35 L, narrow peduncle
            shape = np.where(xi < 0.35, np.sqrt(np.clip(1 - ((0.35 - xi) / 0.35) ** 2, 0, None)) * 0.9 + 0.1,
                             0.06 + 0.94 * np.clip((1 - xi) / 0.65, 0, 1) ** 1.5)
        elif p["profile"] == "shark":
            shape = np.where(xi < 0.3, np.sqrt(np.clip(xi, 1e-3, None) / 0.3),
                             0.08 + 0.92 * np.clip((1 - xi) / 0.7, 0, 1) ** 1.4)
        else:
            raise ValueError(p["profile"])
        unit_vol = np.pi * shape ** 2 * ds
        if p["R"] is not None:
            R = p["R"]
        else:
            rho0 = p["rho_b"] if p["rho_b"] is not None else 1030.0
            R = np.sqrt(p["mass"] / rho0 / unit_vol.sum())
        r = R * shape
        vol = np.pi * r ** 2 * ds
        V = vol.sum()
        if p["rho_b"] is not None and p["R"] is not None:
            M = p["rho_b"] * V
        elif p["R"] is not None:
            M = p["mass"]
        else:
            M = p["mass"]
        lung = np.where((xi > 0.18) & (xi < 0.38), 1.0, 0.0)
        vlung = p["lung_frac"] * V * lung * vol / max((lung * vol).sum(), 1e-12)
        tissue_vol = vol - vlung
        rho_t = M / tissue_vol.sum()
        m = rho_t * tissue_vol
        self.M = M; self.V = V; self.R = R; self.L = L; self.r = r
        self.rho_mean = M / V; self.rho_t = rho_t
        self.h = r * np.sqrt(p["hw"]); self.w = r / np.sqrt(p["hw"])
        self.xs = xs; self.ds = ds; self.vol = vol; self.m = m
        self.xcg = (m * xs).sum() / M
        self.xcb = (vol * xs).sum() / V
        self.per = 1.1 * 2 * np.pi * r * ds
        self.ma_n = p["am_scale"] * RHO * np.pi * self.w ** 2 * ds
        self.ma_ax = p["am_scale"] * p["kappa_ax"] * RHO * vol
        self.NL = NL
        # anatomical segmentation: a stiff caudal-fin block (tail bend + fin, last 15 % of L)
        # and NL-1 equal links over the rest of the body.
        if NL == 1:
            bnd = np.array([0.0, L])
        else:
            xf = (1.0 - p["fin_block"]) * L
            bnd = np.r_[np.linspace(0.0, xf, NL), L]
        self.bnd = bnd; self.lk = np.diff(bnd); self.l = L / NL
        self.link_of = np.clip(np.searchsorted(bnd, xs, side="right") - 1, 0, NL - 1).astype(np.int64)
        self.d_s = xs - bnd[self.link_of]
        # ---- joints (NL-1) ----
        nj = NL - 1
        xj = bnd[1:-1]
        hj = np.interp(xj, xs, self.h); wj = np.interp(xj, xs, self.w)
        I_sec = np.pi * wj * hj ** 3 / 4
        lj = 0.5 * (self.lk[:-1] + self.lk[1:]) if nj > 0 else np.zeros(0)
        self.k_pass = p["E_eff"] * I_sec / np.maximum(lj, 1e-9)
        self.c_pass = self.k_pass * p["zeta_p"]
        xij = xj / L
        if p["flex_weights"] is None:      # neck & tail more mobile than the stiffened trunk
            wgt = np.where(xij < 0.15, 1.0, np.where(xij < 0.55, 0.3, np.where(xij < 0.9, 1.0, 1.5)))
        else:
            wgt = p["flex_weights"](xij)
        # allowed bend per joint = local curvature limit x joint spacing; profile integrates to 'flex'
        if nj > 0:
            kap = wgt / np.sum(wgt * lj) * p["flex"]
            self.phi_max = kap * lj
        else:
            self.phi_max = np.zeros(0)
        self.tau_max = p["sigma_m"] * p["muscle_area_frac"] * np.pi * hj * wj * 0.5 * hj
        # distal inertia about each joint (for PD gains)
        Id = np.array([np.sum((m + self.ma_n)[xs > xx] * (xs[xs > xx] - xx) ** 2) for xx in xj])
        Ip = np.array([np.sum((m + self.ma_n)[xs < xx] * (xs[xs < xx] - xx) ** 2) for xx in xj])
        Id = Id * Ip / (Id + Ip)                  # reduced inertia of the two sides of the joint
        Iloc = np.array([np.sum(m[self.link_of == k + 1] * self.d_s[self.link_of == k + 1] ** 2) for k in range(nj)])
        Id = np.minimum(Id, Iloc) if nj > 0 else Id   # gains limited by the lightest local mode (in air)
        self.Kp = self.tau_max / (0.06 * np.maximum(lj, 1e-9))  # full torque at 0.06 rad/m curvature error
        self.Kd = 2 * 0.7 * np.sqrt(self.Kp * Id)
        self.k_lim = 10 * self.Kp + 10 * self.k_pass
        Tmax_est = 0.5 * RHO * 15.0 ** 2 * p["fin_span"] * p["fin_chord"] * 1.5   # upper bound of fin force
        arm = np.maximum(L - xj, self.l)
        self.k_lim = np.maximum(self.k_lim, 5.0 * Tmax_est * 0.2 * arm / np.maximum(self.phi_max, 1e-3))
        self.c_lim = 2 * 0.5 * np.sqrt(self.k_lim * Id)
        self.P_max = M * p["muscle_frac"] * p["P_spec"]
        self.phidot_max = 2 * np.pi * p["f_max"] * np.maximum(self.phi_max, 1e-6)
        self.wgt = wgt
        # thrust table
        self.Ug, self.Pg, self.Tt, self.Pt, self.Ft = build_thrust_table(
            p["fin_span"], p["fin_chord"], p["heave"], p["f_max"], self.P_max, p["eta_3d"], p["CL_stall"])
        self.s_fin = Ns - 1
        self.s_fore = int(np.argmin(np.abs(xs - p["x_fore"] * L)))
        self.s_hind = int(np.argmin(np.abs(xs - p["x_hind"] * L)))
        self.I_cg = np.sum(m * (xs - self.xcg) ** 2)

    def describe(self):
        return (f"L={self.L:.1f} m M={self.M/1e3:.2f} t V={self.V:.2f} m3 rho={self.rho_mean:.0f} "
                f"x_cg={self.xcg:.2f} x_cb={self.xcb:.2f} Dmax={2*self.R:.2f} P={self.P_max/1e3:.0f} kW "
                f"links={self.NL} stations={self.Ns}")

    def pack(self):
        p = self.p
        sc = np.array([self.L, 2 * self.R, p["k_swim"], p["form"], p["wave_amp"], p["Cd_n"],
                       self.P_max, p["fin_span"], p["beta_fin"], p["ripple"],
                       p["S_fore"], p["S_hind"], p["AR_fl"], p["CLmax_fl"], p["CD0_fl"], self.l, self.M, self.ds])
        lk = self.lk.copy()
        return (sc, self.link_of, self.d_s, self.m, self.vol, self.h, self.w, self.per, self.ma_n, self.ma_ax,
                self.k_pass, self.c_pass, self.phi_max, self.k_lim, self.c_lim, self.tau_max, self.Kp, self.Kd,
                self.phidot_max, self.wgt, self.Ug, self.Pg, self.Tt, self.Pt, self.Ft,
                np.array([self.s_fin, self.s_fore, self.s_hind], dtype=np.int64), lk)


# ----------------------------------------------------------------------------- numerics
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
    """integral of submerged fraction: buoyancy potential E_b = -rho g V G(z)."""
    if z <= -b: return z
    if z >= b: return 0.0
    return -b + 0.5 * (z + b) - (z * z - b * b) / (4 * b)


@njit(cache=True)
def rhs(y, t, n, NL, sc, link_of, d_s, m, vol, h, w, per, ma_n0, ma_ax0,
        k_pass, c_pass, phi_max, k_lim, c_lim, tau_max, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx,
        CL_fore, passive, am_mode, gravity_on, hydro_on, thrust_on, diag, lk):
    L = sc[0]; Dmax = sc[1]; k_swim = sc[2]; form = sc[3]; wave_amp = sc[4]; Cd_n = sc[5]
    P_max = sc[6]; span = sc[7]; beta = sc[8]; ripple = sc[9]
    S_fore = sc[10]; S_hind = sc[11]; AR_fl = sc[12]; CD0_fl = sc[14]; l = sc[15]
    Ns = m.size
    q = y[:n]; qd = y[n:2 * n]
    th = q[2:]; thd = qd[2:]
    ex = np.cos(th); ez = np.sin(th); nx = -ez; nz = ex
    # link start points / velocities / centripetal accelerations
    Px = np.empty(NL); Pz = np.empty(NL); Vx = np.empty(NL); Vz = np.empty(NL); Cx = np.empty(NL); Cz = np.empty(NL)
    Px[0] = q[0]; Pz[0] = q[1]; Vx[0] = qd[0]; Vz[0] = qd[1]; Cx[0] = 0.0; Cz[0] = 0.0
    for i in range(1, NL):
        Px[i] = Px[i - 1] - lk[i - 1] * ex[i - 1]; Pz[i] = Pz[i - 1] - lk[i - 1] * ez[i - 1]
        Vx[i] = Vx[i - 1] - lk[i - 1] * thd[i - 1] * nx[i - 1]; Vz[i] = Vz[i - 1] - lk[i - 1] * thd[i - 1] * nz[i - 1]
        Cx[i] = Cx[i - 1] + lk[i - 1] * thd[i - 1] ** 2 * ex[i - 1]; Cz[i] = Cz[i - 1] + lk[i - 1] * thd[i - 1] ** 2 * ez[i - 1]
    # CG speed for Reynolds number
    Mtot = 0.0; vcx = 0.0; vcz = 0.0
    S0 = np.zeros((NL, 2, 2)); S1 = np.zeros((NL, 2, 2)); S2 = np.zeros((NL, 2, 2))
    Fl = np.zeros((NL, 2)); Ml = np.zeros(NL)
    P_drag = 0.0; P_am = 0.0; P_flip = 0.0; P_thr = 0.0
    KEb = 0.0; KEf = 0.0; PEg = 0.0; PEb = 0.0
    # first pass: speeds
    for s in range(Ns):
        i = link_of[s]; d = d_s[s]
        vx = Vx[i] - d * thd[i] * nx[i]; vz = Vz[i] - d * thd[i] * nz[i]
        vcx += m[s] * vx; vcz += m[s] * vz; Mtot += m[s]
    U = np.sqrt(vcx * vcx + vcz * vcz) / Mtot
    Re = max(U * L / 1.05e-6, 1e5)
    lg = np.log10(Re) - 2.0
    Cf = 0.075 / (lg * lg)
    min_clear = 1e9; frac_out = 0.0; zmin_c = 1e9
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
        if cl_ < min_clear: min_clear = cl_
        if zs_ < zmin_c: zmin_c = zs_
        ve = vx * ex[i] + vz * ez[i]; vn = vx * nx[i] + vz * nz[i]
        ma = ma_ax0[s] * sub; mn = ma_n0[s] * sub
        # A v, Adot_rot v, Adot_sub v
        Avx = ma * ve * ex[i] + mn * vn * nx[i]; Avz = ma * ve * ez[i] + mn * vn * nz[i]
        dd = thd[i] * (ma - mn)
        Arx = dd * (nx[i] * ve + ex[i] * vn); Arz = dd * (nz[i] * ve + ez[i] * vn)
        Asx = subd * (ma_ax0[s] * ve * ex[i] + ma_n0[s] * vn * nx[i])
        Asz = subd * (ma_ax0[s] * ve * ez[i] + ma_n0[s] * vn * nz[i])
        vAsv = vx * Asx + vz * Asz
        if am_mode == 0: chi = 1.0 if subd > 0 else 0.0
        elif am_mode == 1: chi = 1.0
        else: chi = 0.0
        P_am += (0.5 - chi) * vAsv
        # external forces
        Fx = 0.0; Fz = 0.0
        if gravity_on:
            Fz += -m[s] * 9.81 + 1025.0 * 9.81 * vol[s] * sub
            PEg += m[s] * 9.81 * zs_
            if hydro_on:
                PEb += -1025.0 * 9.81 * vol[s] * _Gb(zs_, b)
        if hydro_on and sub > 0:
            depth = -zs_
            if depth < 0: depth = 0.0
            wave = 1.0 + wave_amp * np.exp(-depth / Dmax)
            fa = -0.5 * 1025.0 * Cf * form * k_swim * per[s] * wave * sub * abs(ve) * ve
            fn = -0.5 * 1025.0 * Cd_n * (2 * w[s] * sc[17]) * sub * abs(vn) * vn
            dfx = fa * ex[i] + fn * nx[i]; dfz = fa * ez[i] + fn * nz[i]
            Fx += dfx; Fz += dfz; P_drag += dfx * vx + dfz * vz
        if hydro_on and (s == sidx[1] or s == sidx[2]) and sub > 0:
            Uf = np.sqrt(vx * vx + vz * vz)
            if Uf > 1e-6:
                S = S_fore if s == sidx[1] else S_hind
                CL = CL_fore if s == sidx[1] else 0.0
                qf = 0.5 * 1025.0 * Uf * Uf * S * sub
                ux = vx / Uf; uz = vz / Uf
                Lx = -uz * qf * CL; Lz = ux * qf * CL
                CD = CD0_fl + CL * CL / (np.pi * AR_fl * 0.8)
                Dx = -ux * qf * CD; Dz = -uz * qf * CD
                Fx += Lx + Dx; Fz += Lz + Dz; P_flip += (Lx + Dx) * vx + (Lz + Dz) * vz
        KEb += 0.5 * m[s] * (vx * vx + vz * vz)
        KEf += 0.5 * (vx * Avx + vz * Avz)
        # mass matrices (body + added) aggregated per link
        Mxx = m[s] + ma * ex[i] * ex[i] + mn * nx[i] * nx[i]
        Mxz = ma * ex[i] * ez[i] + mn * nx[i] * nz[i]
        Mzz = m[s] + ma * ez[i] * ez[i] + mn * nz[i] * nz[i]
        S0[i, 0, 0] += Mxx; S0[i, 0, 1] += Mxz; S0[i, 1, 0] += Mxz; S0[i, 1, 1] += Mzz
        S1[i, 0, 0] += d * Mxx; S1[i, 0, 1] += d * Mxz; S1[i, 1, 0] += d * Mxz; S1[i, 1, 1] += d * Mzz
        S2[i, 0, 0] += d * d * Mxx; S2[i, 0, 1] += d * d * Mxz; S2[i, 1, 0] += d * d * Mxz; S2[i, 1, 1] += d * d * Mzz
        # bias forces
        fx = Fx - (Mxx * cx + Mxz * cz) - Arx - chi * Asx
        fz = Fz - (Mxz * cx + Mzz * cz) - Arz - chi * Asz
        Fl[i, 0] += fx; Fl[i, 1] += fz
        Ml[i] += -d * (fx * nx[i] + fz * nz[i])
        Ml[i] += -(vx * Avz - vz * Avx)                      # Munk moment
    # ---- thrust at the fin (last station) ----
    T = 0.0; f_tb = 0.0; P_fin = 0.0
    # joints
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
        P_act += 0.0
        tau[k] = ta
        # store passive in separate array via diag later
        tp_k = tp
        tau[k] = ta
        diag[20 + k] = tp_k
    # power budget: positive bending power reduces the power available to the tail
    Ppos = 0.0
    for k in range(nj):
        phid = thd[k + 1] - thd[k]
        pw = tau[k] * phid
        if pw > 0: Ppos += pw
    if Ppos > P_max and Ppos > 0:
        r_ = P_max / Ppos
        for k in range(nj):
            if tau[k] * (thd[k + 1] - thd[k]) > 0: tau[k] *= r_
        Ppos = P_max
    for k in range(nj):
        phid = thd[k + 1] - thd[k]
        P_act += tau[k] * phid
        if tau[k] * phid < 0: P_neg += -tau[k] * phid
    if thrust_on:
        s = sidx[0]; i = link_of[s]; d = d_s[s]
        zf = Pz[i] - d * ez[i]
        vx = Vx[i] - d * thd[i] * nx[i]; vz = Vz[i] - d * thd[i] * nz[i]
        Ufin = vx * ex[i] + vz * ez[i]
        Pav = P_max - Ppos
        if Pav < 0: Pav = 0.0
        vent = -zf / (0.5 * span + 0.3)
        if vent < 0: vent = 0.0
        if vent > 1: vent = 1.0
        Tm = _interp2(Ug, Pg, Tt, Ufin, Pav)
        f_tb = _interp2(Ug, Pg, Ft, Ufin, Pav)
        P_fin = _interp2(Ug, Pg, Pt, Ufin, Pav) * vent
        T = Tm * vent * (1.0 + ripple * np.cos(4 * np.pi * f_tb * t))
        # thrust along the axis of the stiff caudal-fin block (last link).  Elongated-body theory
        # puts the reactive thrust along the tail tangent; the fin block is a rigid anatomical unit
        # (tail bend + fin), so this is a follower load on a stiff segment, carried by the column.
        ux = ex[NL - 1]; uz = ez[NL - 1]
        cb = np.cos(beta); sb = np.sin(beta)
        tx = T * (cb * ux + sb * uz); tz = T * (cb * uz - sb * ux)
        Fl[i, 0] += tx; Fl[i, 1] += tz
        Ml[i] += -d * (tx * nx[i] + tz * nz[i])
        P_thr = tx * vx + tz * vz
    # ---- assemble generalised mass matrix and force ----
    Mm = np.zeros((n, n)); Q = np.zeros(n)
    for i in range(NL):
        # columns: u_j = -l n_j (j<i), own = -S1 n_i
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
    # forces
    Fsum_x = 0.0; Fsum_z = 0.0
    for i in range(NL - 1, -1, -1):
        Q[2 + i] += Ml[i] + (-lk[i] * nx[i]) * Fsum_x + (-lk[i] * nz[i]) * Fsum_z
        Fsum_x += Fl[i, 0]; Fsum_z += Fl[i, 1]
    Q[0] += Fsum_x; Q[1] += Fsum_z
    for k in range(nj):
        tt = tau[k] + diag[20 + k]
        Q[2 + k + 1] += tt; Q[2 + k] -= tt
    qdd = np.linalg.solve(Mm, Q)
    dy = np.zeros(y.size)
    dy[:n] = qd; dy[n:2 * n] = qdd
    # energy-ledger rates
    dy[2 * n + 0] = P_thr
    dy[2 * n + 1] = P_drag
    dy[2 * n + 2] = P_flip
    dy[2 * n + 3] = P_act
    dy[2 * n + 4] = P_pd
    dy[2 * n + 5] = P_am
    dy[2 * n + 6] = P_fin + Ppos        # muscle mechanical work (tail + positive bending)
    dy[2 * n + 7] = P_neg               # negative (eccentric) muscle work
    diag[0] = KEb; diag[1] = KEf; diag[2] = PEg; diag[3] = PEb; diag[4] = PEel
    diag[5] = min_clear; diag[6] = frac_out; diag[7] = T; diag[8] = U; diag[9] = Ppos
    diag[10] = P_fin; diag[11] = f_tb; diag[12] = zmin_c
    return dy


NW = 8


@njit(cache=True)
def run(y0, NL, sc, link_of, d_s, m, vol, h, w, per, ma_n0, ma_ax0, k_pass, c_pass, phi_max, k_lim, c_lim,
        tau_max, Kp, Kd, phidot_max, wgt, Ug, Pg, Tt, Pt, Ft, sidx, lk, cp, dt, tmax, rec_every,
        am_mode, gravity_on, hydro_on, thrust_on, xcg_idx_link, t_head_exit0):
    """cp (control parameters):
     0 gam1 1 gam2 2 d_switch(head depth, m) 3 use_flip 4 Kp_att 5 Kd_att 6 use_body_steer 7 Kc_body
     8 curv_amp(-1..1, x phi_max) 9 curv_mode(0 whole,1 posterior,2 anterior) 10 curv_t0 (s after head exit)
     11 curv_ramp (s) 12 passive(0/1) 13 flip_after_exit 14 gam_post 15 attitude_on(0/1)
     16 curv_dur (s, <=0: hold)"""
    n = NL + 2
    nj = NL - 1
    y = y0.copy()
    nsteps = int(tmax / dt)
    nrec = nsteps // rec_every + 2
    R = np.zeros((nrec, 2 + 2 * (NL + 1) + 24))
    phi_ref = np.zeros(max(nj, 1))
    for k in range(nj):
        phi_ref[k] = y[2 + k + 1] - y[2 + k]
    diag = np.zeros(20 + max(nj, 1))
    out = np.zeros(24)
    out[0] = -1.0         # v_head_exit
    out[1] = -1e9         # max clearance (min over body of z-h)
    out[2] = 0.0          # max fraction out
    out[3] = -1e9         # max CG height
    out[4] = 0.0          # airborne time
    out[5] = 0.0          # airborne horizontal distance (CG)
    out[6] = -1.0         # time of head exit
    out[7] = 0.0          # pitch angle at head exit
    out[8] = 0.0          # E_muscle at head exit
    out[9] = -1e9         # max centre-line clearance
    t_exit = t_head_exit0
    x_air0 = 0.0; airborne = False; was_air = False
    ir = 0
    t = 0.0
    CL = 0.0
    for step in range(nsteps):
        th = y[2:n]; thd = y[n + 2:2 * n]
        head_z = y[1]
        # head exit event
        if t_exit < 0 and head_z >= 0:
            t_exit = t
            vh = np.sqrt(y[n] ** 2 + y[n + 1] ** 2)
            out[0] = vh; out[6] = t; out[7] = th[xcg_idx_link]; out[8] = y[2 * n + 6]
        before = t_exit < 0
        # ---------------- control (zero-order hold) ----------------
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
                tgt = e_ * phi_max[k]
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
                tgt = cp[8] * phi_max[k] * sh * ramp
            dlt = tgt - phi_ref[k]
            mx = phidot_max[k] * dt
            if dlt > mx: dlt = mx
            if dlt < -mx: dlt = -mx
            phi_ref[k] += dlt
        # ---------------- RK4 ----------------
        k1 = rhs(y, t, n, NL, sc, link_of, d_s, m, vol, h, w, per, ma_n0, ma_ax0, k_pass, c_pass, phi_max, k_lim,
                 c_lim, tau_max, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, CL, cp[12], am_mode, gravity_on,
                 hydro_on, thrust_on, diag, lk)
        if step % rec_every == 0 and ir < nrec:
            R[ir, 0] = t; R[ir, 1] = CL
            # joint positions
            px = y[0]; pz = y[1]
            R[ir, 2] = px; R[ir, 3] = pz
            for i in range(NL):
                px -= lk[i] * np.cos(th[i]); pz -= lk[i] * np.sin(th[i])
                R[ir, 4 + 2 * i] = px; R[ir, 5 + 2 * i] = pz
            base = 2 + 2 * (NL + 1)
            for kk in range(13):
                R[ir, base + kk] = diag[kk]
            for kk in range(NW):
                if base + 13 + kk < R.shape[1]:
                    R[ir, base + 13 + kk] = y[2 * n + kk]
            ir += 1
        # diagnostics from k1 (state at t)
        clear = diag[5]; fout = diag[6]
        if clear > out[1]:
            out[1] = clear; out[12] = y[2 * n + 6]; out[13] = t
        if out[14] == 0.0 and clear > 0:
            out[14] = y[2 * n + 6]                  # muscle energy (full phase) at first full clearance
        if diag[12] > out[9]: out[9] = diag[12]
        if fout > out[2]: out[2] = fout
        # CG
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt, n, NL, sc, link_of, d_s, m, vol, h, w, per, ma_n0, ma_ax0, k_pass,
                 c_pass, phi_max, k_lim, c_lim, tau_max, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, CL, cp[12],
                 am_mode, gravity_on, hydro_on, thrust_on, diag, lk)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt, n, NL, sc, link_of, d_s, m, vol, h, w, per, ma_n0, ma_ax0, k_pass,
                 c_pass, phi_max, k_lim, c_lim, tau_max, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, CL, cp[12],
                 am_mode, gravity_on, hydro_on, thrust_on, diag, lk)
        k4 = rhs(y + dt * k3, t + dt, n, NL, sc, link_of, d_s, m, vol, h, w, per, ma_n0, ma_ax0, k_pass, c_pass,
                 phi_max, k_lim, c_lim, tau_max, Kp, Kd, phi_ref, Ug, Pg, Tt, Pt, Ft, sidx, CL, cp[12], am_mode,
                 gravity_on, hydro_on, thrust_on, diag, lk)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        # CG position (approx from stations would be costly; use mass-weighted link centres)
        if clear > 0:
            if not airborne:
                airborne = True
                x_air0 = y[0]
            out[4] += dt
            out[5] = y[0] - x_air0
            was_air = True
        else:
            airborne = False
        if (not before) and y[1] < -0.9 * sc[0] and y[n + 1] < 0:
            break
        if before and t > tmax * 0.98:
            break
    out[10] = t
    out[11] = ir
    return y, R[:ir], out


# ----------------------------------------------------------------------------- python driver
def cg_of(an, y):
    NL = an.NL; th = y[2:NL + 2]
    Px = np.empty(NL); Pz = np.empty(NL)
    Px[0], Pz[0] = y[0], y[1]
    for i in range(1, NL):
        Px[i] = Px[i - 1] - an.lk[i - 1] * np.cos(th[i - 1]); Pz[i] = Pz[i - 1] - an.lk[i - 1] * np.sin(th[i - 1])
    i = an.link_of; d = an.d_s
    xs = Px[i] - d * np.cos(th[i]); zs = Pz[i] - d * np.sin(th[i])
    return (an.m * xs).sum() / an.M, (an.m * zs).sum() / an.M, xs, zs


def approach_1d(an, gam, dist, v0=2.0, dt=0.01):
    """straight-line deep-water run-up (all links aligned). Returns speed after 'dist' metres and muscle energy."""
    p = an.p
    sinG = np.sin(gam)
    ma = an.ma_ax.sum()
    v = v0; s = 0.0; E = 0.0; t = 0.0
    while s < dist and t < 300:
        Re = max(v * an.L / NU, 1e5); Cf = 0.075 / (np.log10(Re) - 2) ** 2
        D = 0.5 * RHO * Cf * p["form"] * p["k_swim"] * an.per.sum() * v * v \
            + 0.5 * RHO * v * v * (p["S_fore"] + p["S_hind"]) * p["CD0_fl"]
        T = np.interp(v, an.Ug, an.Tt[:, -1])
        Pu = np.interp(v, an.Ug, an.Pt[:, -1])
        a = (T - D - (an.M - RHO * an.V) * G * sinG) / (an.M + ma)
        v = max(v + a * dt, 0.05); s += v * dt; E += Pu * dt; t += dt
    return v, E, t


CTRL_DEFAULT = dict(gam1=90.0, gam2=None, d_switch=0.0, use_flip=1, Kp_att=4.0, Kd_att=2.0,
                    use_body_steer=0, Kc_body=3.0, curv_amp=0.0, curv_mode=0, curv_t0=0.0, curv_ramp=0.4,
                    passive=0, flip_after_exit=0, gam_post=None, attitude_on=1, curv_dur=0.0)


def simulate(an, ctrl=None, runup=80.0, v0=2.0, dt=1e-3, tmax=12.0, rec_every=20, am_mode=0,
             gravity_on=1, hydro_on=1, thrust_on=1, start_dist=None, y0=None):
    c = dict(CTRL_DEFAULT); c.update(ctrl or {})
    if c["gam2"] is None: c["gam2"] = c["gam1"]
    if c["gam_post"] is None: c["gam_post"] = c["gam2"]
    cp = np.array([np.radians(c["gam1"]), np.radians(c["gam2"]), c["d_switch"], c["use_flip"], c["Kp_att"],
                   c["Kd_att"], c["use_body_steer"], c["Kc_body"], c["curv_amp"], c["curv_mode"], c["curv_t0"],
                   c["curv_ramp"], c["passive"], c["flip_after_exit"], np.radians(c["gam_post"]),
                   c["attitude_on"], c["curv_dur"]], dtype=np.float64)
    NL = an.NL; n = NL + 2
    gam = np.radians(c["gam1"])
    E0 = 0.0
    if y0 is None:
        sd = start_dist if start_dist is not None else min(runup, 2.0 * an.L)
        pre = runup - sd
        if pre > 0:
            v, E0, _ = approach_1d(an, gam, pre, v0)
        else:
            v = v0
        y0 = np.zeros(2 * n + NW)
        y0[0] = -sd * np.cos(gam); y0[1] = -sd * np.sin(gam)
        y0[2:n] = gam
        y0[n] = v * np.cos(gam); y0[n + 1] = v * np.sin(gam)
    i_cg = int(np.clip(np.searchsorted(an.bnd, an.xcg, side='right') - 1, 0, NL - 1))
    args = an.pack()
    y, R, out = run(y0, NL, *args, cp, dt, tmax, rec_every, am_mode, gravity_on, hydro_on, thrust_on, i_cg, -1.0)
    res = dict(v_head_exit=out[0], max_clear=out[1], max_frac_out=out[2], airborne_time=out[4],
               airborne_dist=out[5], t_head_exit=out[6], pitch_exit=np.degrees(out[7]),
               E_muscle_runup=E0, E_muscle_full=y[2 * n + 6], max_clear_centre=out[9], t_end=out[10],
               E_at_maxclear=E0 + out[12], t_maxclear=out[13], E_at_fullexit=(E0 + out[14]) if out[14] > 0 else np.nan)
    res["E_muscle_total"] = E0 + res["E_muscle_full"]
    res["R"] = R; res["y"] = y; res["NL"] = NL; res["ctrl"] = c
    # CG history from record
    return res


def unpack_record(an, R):
    NL = an.NL
    t = R[:, 0]; CL = R[:, 1]
    pts = R[:, 2:2 + 2 * (NL + 1)].reshape(len(t), NL + 1, 2)
    base = 2 + 2 * (NL + 1)
    d = R[:, base:base + 13]
    W = R[:, base + 13:base + 13 + NW]
    names = ["KEb", "KEf", "PEg", "PEb", "PEel", "clear", "frac_out", "T", "U", "Pbend", "Pfin", "f", "zmin"]
    D = {k: d[:, i] for i, k in enumerate(names)}
    wn = ["W_thrust", "W_drag", "W_flip", "W_act", "W_passdamp", "W_am", "E_muscle", "W_neg"]
    for i, k in enumerate(wn): D[k] = W[:, i]
    D["t"] = t; D["CL"] = CL; D["pts"] = pts
    return D


def classify(res, L):
    """regimes: 0 head only, 1 partial, 2 nearly complete, 3 full, 4 full with margin (>=0.1 L)"""
    f = res["max_frac_out"]; c = res["max_clear"]
    if c > 0.1 * L: return 4
    if c > 0: return 3
    if f >= 0.8: return 2
    if f >= 0.3: return 1
    return 0


REGIMES = ["только голова", "частичный выход", "почти полный", "полный отрыв", "отрыв с запасом ≥0.1L"]
