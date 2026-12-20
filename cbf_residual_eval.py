"""Exact interval-box CBF residuals (port of cbf_residual_eval.m).

The uncertain performance term is s_eff'*E*u with s_eff = B'*s. Envelope
rows are hard; the performance row has a nonnegative admissible slack.
NaN/Inf inputs never become zero through residual truncation.

Cenv is a dict with 'A' (3,3), 'b' (3,), 'B' (3,3).
Returns (delta_s, delta_env(3,), deviation, hard_residual, delta_s_raw).
"""
import math

import numpy as np


def cbf_residual_eval(u, u_nom, s_eff, drift, Cenv, emin, emax,
                      residual_tol=0.0):
    u = np.asarray(u, dtype=float).reshape(3)
    u_nom = np.asarray(u_nom, dtype=float).reshape(3)
    cs = np.asarray(s_eff, dtype=float).reshape(3)
    emin = np.asarray(emin, dtype=float).reshape(3)
    emax = np.asarray(emax, dtype=float).reshape(3)
    A = np.asarray(Cenv['A'], dtype=float)
    b = np.asarray(Cenv['b'], dtype=float).reshape(3)

    if (not np.isscalar(residual_tol)
            or not math.isfinite(residual_tol) or residual_tol < 0):
        raise ValueError('residual_tol must be a finite nonnegative scalar')

    drift_scalar = float(drift)
    if (not np.all(np.isfinite(u)) or not np.all(np.isfinite(u_nom))
            or not np.all(np.isfinite(cs))
            or not math.isfinite(drift_scalar)
            or np.any(np.isnan(A)) or np.any(np.isnan(b))
            or not np.all(np.isfinite(emin)) or not np.all(np.isfinite(emax))
            or np.any(emin > emax)):
        return (math.nan, np.full(3, math.nan), math.nan, math.nan, math.nan)

    # Negative-infinite Cenv.b is an infeasible problem.
    if np.any(np.isinf(b) & (b < 0)) or np.any(np.isinf(A)):
        return (math.nan, np.full(3, math.nan),
                float(np.linalg.norm(u - u_nom)), math.nan, math.nan)

    # Analytic endpoint selection: e_i = emax_i when cs_i*u_i >= 0,
    # emin_i otherwise. At zero coefficient the product is exactly zero.
    csu = cs * u
    eworst = np.where(csu >= 0, emax, emin)
    delta_s_raw = drift_scalar + csu.sum() + float(np.sum(csu * eworst))
    delta_s = max(0.0, delta_s_raw)

    delta_env = np.zeros(3)
    for i in range(3):
        cu = A[i, :] * u
        ew = np.where(cu >= 0, emax, emin)
        delta_env[i] = max(0.0, b[i] + cu.sum() + float(np.sum(cu * ew)))

    deviation = float(np.linalg.norm(u - u_nom))
    hard_residual = float(np.max(delta_env))
    return delta_s, delta_env, deviation, hard_residual, delta_s_raw