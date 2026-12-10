"""
2D unsteady discrete-vortex method (free wake) for a flapping thin plate:
Katz & Plotkin style lumped-vortex panels + Kelvin condition + free wake.
Thrust from vortex impulse (includes leading-edge suction),
input power from unsteady-Bernoulli panel loads.
Non-dimensional: chord c=1, U=1, rho=1.
"""
import numpy as np
from scipy.special import hankel2
from numba import njit


@njit(cache=True, fastmath=True)
def _induced(px, py, vx, vy, G, delta):
    n = px.size; m = vx.size
    u = np.zeros(n); v = np.zeros(n)
    d2 = delta * delta
    for i in range(n):
        su = 0.0; sv = 0.0
        for j in range(m):
            dx = px[i] - vx[j]; dy = py[i] - vy[j]
            f = G[j] / (2 * np.pi * (dx * dx + dy * dy + d2))
            su -= dy * f; sv += dx * f
        u[i] = su; v[i] = sv
    return u, v


def induced(px, py, vx, vy, G, delta):
    return _induced(np.ascontiguousarray(px, dtype=np.float64), np.ascontiguousarray(py, dtype=np.float64),
                    np.ascontiguousarray(vx, dtype=np.float64), np.ascontiguousarray(vy, dtype=np.float64),
                    np.ascontiguousarray(G, dtype=np.float64), float(delta))


def flap(k, h_c, theta0, phi=np.pi / 2, pivot=0.25, N=24, cycles=5, spc=100,
         delta=0.03, return_hist=False):
    c, U = 1.0, 1.0
    om = 2 * k * U / c                 # k = omega*b/U, b=c/2
    T = 2 * np.pi / om
    dt = T / spc
    nst = cycles * spc
    xe = np.linspace(0, c, N + 1)
    dc = np.diff(xe)
    xb = xe[:-1] + 0.25 * dc - pivot   # chordwise, relative to pivot
    xc = xe[:-1] + 0.75 * dc - pivot
    xte = c - pivot
    wx = np.zeros(0); wy = np.zeros(0); wG = np.zeros(0)
    Gb_prev = np.zeros(N)
    cum_prev = np.zeros(N)
    hist = []; CUM = []; QG = []; VN = []
    for n in range(nst + 1):
        t = n * dt
        h = h_c * np.sin(om * t); hd = h_c * om * np.cos(om * t)
        th = theta0 * np.sin(om * t + phi); thd = theta0 * om * np.cos(om * t + phi)
        tv = np.array([np.cos(th), -np.sin(th)]); nv = np.array([np.sin(th), np.cos(th)])
        def pos(xr): return xr * tv[0], h + xr * tv[1]
        def vel(xr): return -xr * np.sin(th) * thd + 0 * xr, hd - xr * np.cos(th) * thd
        bx, by = pos(xb); cx, cy = pos(xc); tx, ty = pos(np.array([xte]))
        vtx, vty = vel(np.array([xte]))
        # new wake vortex
        nx = tx[0] + 0.3 * dt * (U - vtx[0]); ny = ty[0] + 0.3 * dt * (-vty[0])
        # influence matrix
        A = np.zeros((N + 1, N + 1))
        dx = cx[:, None] - np.append(bx, nx)[None, :]
        dy = cy[:, None] - np.append(by, ny)[None, :]
        r2 = dx ** 2 + dy ** 2
        A[:N] = (-dy * nv[0] + dx * nv[1]) / (2 * np.pi * r2)
        A[N] = 1.0
        uw, vw = induced(cx, cy, wx, wy, wG, delta) if wG.size else (0 * cx, 0 * cx)
        vbx, vby = vel(xc)
        rhs = np.zeros(N + 1)
        rhs[:N] = -((U - vbx + uw) * nv[0] + (-vby + vw) * nv[1])
        rhs[N] = -wG.sum()
        sol = np.linalg.solve(A, rhs)
        Gb, Gn = sol[:N], sol[N]
        wx = np.append(wx, nx); wy = np.append(wy, ny); wG = np.append(wG, Gn)
        # panel loads (unsteady Bernoulli)
        uwb, vwb = induced(bx, by, wx, wy, wG, delta)
        vbbx, vbby = vel(xb)
        Qt = (U - vbbx + uwb) * tv[0] + (-vbby + vwb) * tv[1]
        cum = np.cumsum(Gb)
        CUM.append(cum); QG.append(Qt * Gb); VN.append(vbbx * nv[0] + vbby * nv[1])
        P_in = 0.0; Fy_p = 0.0
        # vortex impulse (fluid frame-invariant since total circulation = 0)
        allx = np.append(bx, wx); ally = np.append(by, wy); allG = np.append(Gb, wG)
        Ix = np.sum(allG * ally); Iy = -np.sum(allG * allx)
        hist.append((t, Ix, Iy, P_in, Fy_p, h, th))
        cum_prev = cum
        # convect wake (free wake)
        ub, vb_ = induced(wx, wy, bx, by, Gb, delta)
        uww, vww = induced(wx, wy, wx, wy, wG, delta)
        wx = wx + dt * (U + ub + uww); wy = wy + dt * (vb_ + vww)
    H = np.array(hist)
    t = H[:, 0]
    CUM = np.array(CUM); QG = np.array(QG); VN = np.array(VN)
    dcum = np.gradient(CUM, t, axis=0)            # central difference in time
    Fn = -(QG + dc[None, :] * dcum)               # normal force per panel (along nv)
    H[:, 3] = -np.sum(Fn * VN, axis=1)
    Fx = -np.gradient(H[:, 1], t); Fy = -np.gradient(H[:, 2], t)
    m = t >= t[-1] - 2 * T            # average over last two cycles
    CT = np.mean(-Fx[m]) / 0.5        # force/(0.5 rho U^2 c)
    CP = np.mean(H[m, 3]) / 0.5       # power/(0.5 rho U^3 c)
    CL = Fy / 0.5
    out = dict(CT=CT, CP=CP, eta=CT / CP if CP > 0 else np.nan,
               CLmax=np.max(np.abs(CL[m])))
    if return_hist:
        out.update(hist=H, wake=(wx, wy, wG))
    return out


def garrick_plunge(k, h_b):
    C = hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
    F, G = C.real, C.imag
    CT = np.pi * k ** 2 * h_b ** 2 * (F ** 2 + G ** 2)
    CP = np.pi * k ** 2 * h_b ** 2 * F
    return CT, CP, CT / CP


if __name__ == "__main__":
    print("Validation: pure plunge, h/c=0.1 (small amplitude) vs Garrick (1936)")
    print(" k     CT_dvm  CT_garr   eta_dvm eta_garr")
    for k in [0.2, 0.5, 1.0, 2.0]:
        r = flap(k, 0.1, 0.0, cycles=6)
        g = garrick_plunge(k, 0.2)
        print(f"{k:4.1f}  {r['CT']:.4f}  {g[0]:.4f}   {r['eta']:.3f}   {g[2]:.3f}")
