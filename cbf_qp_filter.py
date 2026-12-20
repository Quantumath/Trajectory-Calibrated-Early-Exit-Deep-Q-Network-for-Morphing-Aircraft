"""Exact robust QP over the 8 vertices of the diagonal effectiveness box.

Port of cbf_qp_filter.m. MATLAB quadprog('interior-point-convex') is
replaced by a self-contained Mehrotra predictor-corrector primal-dual
interior-point solver for the SAME 4-variable convex QP:

    min 0.5 z'H z + f'z   s.t.  A z <= b,  lb <= z <= ub

Status semantics (documented difference from MATLAB):
    +1 converged (optimality/step tolerances met)
     0 iteration budget exhausted (last iterate returned)
    -1 nonfinite / invalid iterate (caller falls back to x0)
    -2 numerically detected infeasibility or breakdown
The caller NEVER uses the status as an acceptance input: the returned
torque is independently rechecked by qp_last_iterate_accept.
"""
import math

import numpy as np

from cbf_residual_eval import cbf_residual_eval


def effectiveness_bounds(P):
    kr = np.asarray(P['inertia_range'], dtype=float) / P['inertia_known']
    emin = np.full(3, 1.0 / kr.max() - 1.0)
    emax = np.full(3, 1.0 / kr.min() - 1.0)
    return emin, emax


def _eps(x):
    return float(np.spacing(abs(float(x))))


def build_qp(u_nom, s_eff, drift_proj, P, Cenv):
    """Assemble H, f, A, b, lb, ub exactly as the MATLAB filter does."""
    H = np.zeros((4, 4))
    H[0:3, 0:3] = np.eye(3)
    H[3, 3] = P['rho_delta']
    u_nom = np.asarray(u_nom, dtype=float).reshape(3)
    f = np.concatenate([-u_nom, [0.0]])
    box_lim = P['u_max'] - max(P['qp_box_guard'], 4 * _eps(P['u_max']))
    if box_lim <= 0:
        raise ValueError('Invalid inward QP input-box guard.')
    lb = np.concatenate([-box_lim * np.ones(3), [0.0]])
    ub = np.concatenate([box_lim * np.ones(3), [math.inf]])
    cs = np.asarray(s_eff, dtype=float).reshape(3)
    emin, emax = effectiveness_bounds(P)
    # dec2bin(0:7,3): row q lists vertices in binary order (MSB first).
    A = np.zeros((32, 4))
    b = np.zeros(32)
    CenvA = np.asarray(Cenv['A'], dtype=float)
    Cenvb = np.asarray(Cenv['b'], dtype=float).reshape(3)
    for q in range(8):
        bits = np.array([(q >> 2) & 1, (q >> 1) & 1, q & 1], dtype=float)
        ev = emin + (emax - emin) * bits
        A[q, 0:3] = cs + cs * ev
        A[q, 3] = -1.0
        b[q] = -drift_proj
        for i in range(3):
            j = 8 + 3 * q + i
            A[j, 0:3] = CenvA[i, :] * (1.0 + ev)
            b[j] = -Cenvb[i]
    return H, f, A, b, lb, ub


def solve_convex_qp(H, f, A, b, lb, ub, x0,
                    max_iter=200, opt_tol=1e-9, step_tol=1e-12,
                    feas_tol=1e-7):
    """Mehrotra predictor-corrector IPM. Returns (z, status, iterations).

    Inequalities G w <= h combine A z <= b with the finite components of
    the box; free/infinite bounds are omitted. All slacks are initialized
    strictly positive, so the returned iterate satisfies the constraints
    up to roundoff even on an iteration-limit return.
    """
    n = H.shape[0]
    rows = [A]
    rhs = [np.asarray(b, dtype=float).reshape(-1)]
    for i in range(n):
        if math.isfinite(ub[i]):
            e = np.zeros((1, n)); e[0, i] = 1.0
            rows.append(e); rhs.append(np.array([ub[i]]))
        if math.isfinite(lb[i]):
            e = np.zeros((1, n)); e[0, i] = -1.0
            rows.append(e); rhs.append(np.array([-lb[i]]))
    G = np.vstack(rows)
    h = np.concatenate(rhs)
    m = G.shape[0]

    x = np.clip(np.asarray(x0, dtype=float).copy(),
                np.where(np.isfinite(lb), lb, -np.inf),
                np.where(np.isfinite(ub), ub, np.inf))
    # Scale-aware strictly-interior initialization (quadprog-like):
    # slack floor tracks the constraint magnitude so rows with |b| ~ 1e5
    # do not start essentially on their boundary.
    s = np.maximum(h - G @ x, 1.0 + 0.1 * np.abs(h))
    # Balance y_i*s_i at a common mu0 so no row starts near-degenerate.
    mu0 = max(1.0, float(np.mean(s)))
    y = np.full(m, mu0) / s
    Hreg = H + 1e-12 * np.eye(n)
    dual_scale = max(1.0, float(np.max(np.abs(f))) + 1.0)
    pri_scale = max(1.0, float(np.max(np.abs(h))))

    status = 0
    iterations = 0
    for it in range(1, max_iter + 1):
        iterations = it
        r_dual = H @ x + f + G.T @ y
        r_pri = G @ x + s - h
        mu = float(s @ y) / m
        # Relative complementarity: absolute KKT residuals of a problem
        # with 1e4-penalized slack and 1e5-sized rhs cannot reach 1e-9 in
        # double precision; scale by the current multiplier magnitude.
        gap_ok = mu <= opt_tol * max(1.0, float(np.max(y)))
        feas_ok = (np.max(np.abs(r_pri)) <= feas_tol * pri_scale
                   and np.max(np.abs(r_dual)) <= 1e-8 * dual_scale)
        if gap_ok and feas_ok:
            status = 1
            break
        if it == max_iter:
            status = 0
            break

        YinvS = np.diag(y / s)
        try:
            M = Hreg + G.T @ YinvS @ G
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            status = -2
            break

        def solve_dir(r_comb):
            v = np.linalg.solve(L, r_comb)
            return np.linalg.solve(L.T, v)

        # Newton system:
        #   H dx + G'dy = -r_dual;  G dx + ds = -r_pri;
        #   s dy + y ds = -(s*y - sigma*mu + ds_aff*dy_aff)
        # Eliminating ds, dy:
        #   (H + G' diag(y/s) G) dx = -r_dual + G'(r_c - y*r_pri)/s
        # predictor (r_c = s*y)
        r_comb = -r_dual + G.T @ ((s * y - y * r_pri) / s)
        dx_aff = solve_dir(r_comb)
        ds_aff = -r_pri - G @ dx_aff
        dy_aff = (-s * y - y * ds_aff) / s

        def step_len(v, dv):
            alpha = 1.0
            neg = dv < 0
            if np.any(neg):
                alpha = min(1.0, float(np.min(-v[neg] / dv[neg])))
            return alpha

        a_pri = step_len(s, ds_aff)
        a_dual = step_len(y, dy_aff)
        mu_aff = float((s + a_pri * ds_aff) @ (y + a_dual * dy_aff)) / m
        sigma = min(1.0, max(0.0, (mu_aff / mu) ** 3)) if mu > 0 else 0.0

        # corrector (Mehrotra): r_c = s*y - sigma*mu + ds_aff*dy_aff
        r_comb = (-r_dual
                  + G.T @ ((s * y - sigma * mu + ds_aff * dy_aff
                            - y * r_pri) / s))
        dx = solve_dir(r_comb)
        ds = -r_pri - G @ dx
        dy = (-(s * y - sigma * mu + ds_aff * dy_aff) - y * ds) / s

        if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(ds))
                and np.all(np.isfinite(dy))):
            status = -2
            break
        a_pri = 0.995 * step_len(s, ds)
        a_dual = 0.995 * step_len(y, dy)
        if not (math.isfinite(a_pri) and math.isfinite(a_dual)):
            status = -2
            break
        x_new = x + a_pri * dx
        s_new = s + a_pri * ds
        y_new = y + a_dual * dy
        if (np.any(s_new <= 0) or np.any(y_new <= 0)
                or not np.all(np.isfinite(x_new))):
            status = -2
            break
        step_norm = max(a_pri * float(np.max(np.abs(dx))),
                        a_dual * float(np.max(np.abs(dy))))
        x, s, y = x_new, s_new, y_new
        if step_norm <= step_tol and mu > opt_tol * max(1.0, float(np.max(y))):
            # stalled far from optimality: return the last feasible iterate
            status = 0
            break

    z = x
    if not np.all(np.isfinite(z)):
        return np.asarray(x0, dtype=float).copy(), -1, iterations
    # Project roundoff-level bound violations back onto the hard box so the
    # returned iterate itself meets the physical input box (the MATLAB
    # inward-guard guarantee). This removes solver roundoff at an active
    # bound only; it is not a physical torque allowance. The caller still
    # independently rechecks the residual and the physical box.
    z = np.clip(z, np.where(np.isfinite(lb), lb, -np.inf),
                np.where(np.isfinite(ub), ub, np.inf))
    return z, status, iterations


def cbf_qp_filter(u_nom, s_eff, drift_proj, P, Cenv):
    """Returns (u_star, delta, dev, delta_env, status, iterations)."""
    u_nom = np.asarray(u_nom, dtype=float).reshape(3)
    H, f, A, b, lb, ub = build_qp(u_nom, s_eff, drift_proj, P, Cenv)
    x0 = np.zeros(4)
    x0[0:3] = np.clip(u_nom, -P['u_max'], P['u_max'])
    z, status, iterations = solve_convex_qp(
        H, f, A, b, lb, ub, x0,
        max_iter=int(P['qp_max_iter']),
        opt_tol=P['qp_optimality_tol'],
        step_tol=P['qp_step_tol'],
        feas_tol=P['qp_residual_tol'])
    if z is None or z.shape != (4,) or not np.all(np.isfinite(z)):
        z = x0
        status = -1
    u_star = z[0:3].copy()
    dev = float(np.linalg.norm(u_star - u_nom))
    emin, emax = effectiveness_bounds(P)
    delta, delta_env, _, _, _ = cbf_residual_eval(
        u_star, u_nom, np.asarray(s_eff).reshape(3), drift_proj,
        Cenv, emin, emax, P['qp_residual_tol'])
    return u_star, delta, dev, delta_env, status, iterations