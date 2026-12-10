"""
Mosasaurus hoffmannii water-exit model.
2D rigid body (100 segments) with: weight, segment buoyancy (partial submergence),
anisotropic hydrodynamic drag (ITTC-57 friction + form + swimming augmentation,
cross-flow drag), near-surface wave-drag augmentation, added mass (axial, normal,
rotational) of the submerged part, tail-fin thrust from the vortex-method table
limited by muscle power, max tail-beat frequency, fin stall and ventilation.
"""
import numpy as np, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = json.load(open(os.path.join(HERE, "fin_table.json")))
K = np.array([r["k"] for r in TAB]); CT_ = np.array([r["CT"] for r in TAB])
CP_ = np.array([r["CP"] for r in TAB]); CL_ = np.array([r["CLmax"] for r in TAB])

RHO, G, NU = 1025.0, 9.81, 1.05e-6


class Mosasaur:
    def __init__(s, L=13.0, mass=8000.0, rho_b=1030.0, muscle_frac=0.30, P_spec=120.0,
                 f_max=1.0, fin_span=2.0, fin_chord=0.8, heave_amp=1.3, eta_3d=0.85,
                 CL_stall=1.5, k_swim=1.5, form=1.25, wave_amp=4.0, N=100):
        s.__dict__.update(locals()); del s.__dict__["s"]
        s.ds = L / N
        s.x = (np.arange(N) + 0.5) * s.ds                 # from snout
        xi = s.x / L
        shape = np.where(xi < 0.3, (np.clip(xi, 1e-3, None) / 0.3) ** 0.5,
                         0.12 + 0.88 * np.clip((1 - xi) / 0.7, 0, 1) ** 1.3)
        Vol = mass / rho_b
        R = np.sqrt(Vol / np.sum(np.pi * shape ** 2 * s.ds))
        s.r = R * shape; s.R = R
        s.vol = np.pi * s.r ** 2 * s.ds
        s.m_i = rho_b * s.vol
        s.xcg = np.sum(s.m_i * s.x) / mass
        s.xr = s.x - s.xcg                              # +ve toward tail
        s.I = np.sum(s.m_i * s.xr ** 2)
        s.Swet = 1.1 * 2 * np.pi * s.r * s.ds           # compressed section perimeter
        s.Sfin = fin_span * fin_chord; s.AR = fin_span ** 2 / s.Sfin
        s.P = mass * muscle_frac * P_spec               # mechanical burst power, W
        s.x_fin = L - 0.4

    # ---------- propulsion ----------
    def thrust(s, U, depth_fin):
        U = max(U, 0.3)
        best = 0.0
        f3d = s.AR / (s.AR + 2)                         # finite-span (lifting-line) factor
        for f in np.linspace(0.15, s.f_max, 30):
            om = 2 * np.pi * f
            k = om * (s.fin_chord / 2) / U
            k_ = np.clip(k, K[0], K[-1])
            ct = np.interp(k_, K, CT_); cp = np.interp(k_, K, CP_); cl = np.interp(k_, K, CL_)
            if k > K[-1]:                               # extrapolate ~ k^2 (as Garrick)
                ct *= (k / K[-1]) ** 2; cp *= (k / K[-1]) ** 2.6; cl *= (k / K[-1]) ** 2
            q = 0.5 * RHO * U ** 2 * s.Sfin
            T = q * ct * f3d; P = q * U * cp / s.eta_3d
            # stall cap: peak lift coefficient on the relative velocity of the fin
            Vrel2 = U ** 2 + (om * s.heave_amp) ** 2
            cap = s.CL_stall * Vrel2 / (cl * U ** 2)
            if cap < 1: T *= cap; P *= cap
            if P > s.P: T *= s.P / P                    # power limit (reduce amplitude)
            best = max(best, T)
        vent = np.clip(depth_fin / (0.5 * s.fin_span + 0.3), 0, 1)
        return best * vent


def simulate(mo, angle_deg, runup=40.0, v0=2.0, dt=0.002, tmax=14.0, record=False):
    th = np.radians(angle_deg)                          # pitch: + nose up
    e = np.array([np.cos(th), np.sin(th)])
    # head at depth runup*sin(th) below surface... start position of the snout
    head0 = -runup * e
    cg = head0 - mo.xcg * e
    v = v0 * e.copy(); om = 0.0
    constrained = True
    t = 0.0; out = dict(max_frac_out=0, max_clear=-1e9, max_cg_z=-1e9, v_head_exit=None,
                        v_max=0, airborne_time=0.0, airborne_dist=0.0, x_air0=None)
    rec = []
    def seg_state(cg, th, v, om):
        ev = np.array([np.cos(th), np.sin(th)]); nvec = np.array([-np.sin(th), np.cos(th)])
        p = cg[None, :] - mo.xr[:, None] * ev[None, :]          # segment positions
        vel = v[None, :] - om * mo.xr[:, None] * nvec[None, :]   # v + omega x r (r = -xr*e)
        return ev, nvec, p, vel
    while t < tmax:
        ev, nvec, p, vel = seg_state(cg, th, v, om)
        z = p[:, 1]
        depth = -z
        sub = np.clip(0.5 + depth / (2 * mo.r), 0, 1)
        Fb = RHO * G * mo.vol * sub
        Fz = -mo.m_i * G + Fb
        va = vel @ ev; vn = vel @ nvec
        U = max(v @ ev, 0.1)
        Re = max(U * mo.L / NU, 1e5)
        Cf = 0.075 / (np.log10(Re) - 2) ** 2
        D = 2 * mo.R
        wave = 1 + mo.wave_amp * np.exp(-np.clip(depth, 0, None) / D) * (sub > 0)
        Fa = -0.5 * RHO * Cf * mo.form * mo.k_swim * mo.Swet * wave * sub * np.abs(va) * va
        Fnn = -0.5 * RHO * 1.0 * (2 * mo.r * mo.ds) * sub * np.abs(vn) * vn
        zfin = mo.xcg - mo.x_fin
        dfin = -(cg[1] + (mo.xcg - mo.x_fin) * ev[1])
        T = mo.thrust(U, dfin)
        Fx_seg = Fa * ev[0] + Fnn * nvec[0]
        Fz_seg = Fa * ev[1] + Fnn * nvec[1] + Fz
        F = np.array([Fx_seg.sum(), Fz_seg.sum()]) + T * ev
        rx = -mo.xr * ev[0]; rz = -mo.xr * ev[1]
        tau = np.sum(rx * Fz_seg - rz * Fx_seg)         # thrust acts along axis -> no moment
        ma_n = np.sum(RHO * mo.vol * sub)
        ma_a = 0.04 * ma_n
        Ia = np.sum(RHO * mo.vol * sub * mo.xr ** 2)
        head_z = cg[1] + mo.xcg * ev[1]
        if constrained and head_z >= 0:
            constrained = False
            out["v_head_exit"] = float(v @ ev)
        if constrained:
            acc = (F @ ev) / (mo.mass + ma_a) * ev
            alpha = 0.0
        else:
            acc = (F @ ev) / (mo.mass + ma_a) * ev + (F @ nvec) / (mo.mass + ma_n) * nvec
            alpha = tau / (mo.I + Ia)
        v = v + acc * dt; om = om + alpha * dt
        cg = cg + v * dt; th = th + om * dt
        t += dt
        frac_out = np.mean(z > 0)
        clear = z.min()
        out["max_frac_out"] = max(out["max_frac_out"], frac_out)
        out["max_clear"] = max(out["max_clear"], clear)
        out["max_cg_z"] = max(out["max_cg_z"], cg[1])
        out["v_max"] = max(out["v_max"], np.linalg.norm(v))
        if clear > 0:
            out["airborne_time"] += dt
            if out["x_air0"] is None: out["x_air0"] = cg[0]
            out["airborne_dist"] = cg[0] - out["x_air0"]
        if record and (int(round(t / dt)) % 25 == 0):
            rec.append((t, p.copy(), T, np.linalg.norm(v), cg.copy()))
        if not constrained and cg[1] < -mo.L * 0.6 and v[1] < 0:
            break
    out["max_frac_out"] = float(out["max_frac_out"])
    if record: out["rec"] = rec
    return out
