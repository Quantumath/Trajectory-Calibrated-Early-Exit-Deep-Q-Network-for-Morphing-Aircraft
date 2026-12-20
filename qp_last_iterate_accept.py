"""Accept only the independently checked QP last iterate.

Port of qp_last_iterate_accept.m. The solver exit flag is deliberately
NOT an acceptance input. A rejected result requires the caller to apply
the preceding box-feasible torque; the cycle stays uncertified.
"""
import math

import numpy as np

from cbf_residual_eval import cbf_residual_eval


def qp_last_iterate_accept(u_qc, u_nom, s_eff, drift, Cenv, P, overrun=False):
    if not np.isscalar(overrun) or not math.isfinite(float(overrun)):
        raise ValueError('The hold flag must be a finite scalar.')
    u_qc = np.asarray(u_qc, dtype=float).reshape(3)
    delta_qp, delta_env, deviation, post_res, _ = cbf_residual_eval(
        u_qc, u_nom, s_eff, drift, Cenv, P['emin'], P['emax'],
        P['qp_residual_tol'])
    bad_residual = (not math.isfinite(post_res)) or post_res > P['qp_residual_tol']
    torque_box_failed = (not np.all(np.isfinite(u_qc))
                         or bool(np.any(np.abs(u_qc) > P['u_max'])))
    rejected = bool(overrun) or bad_residual or torque_box_failed
    return {
        'accepted': not rejected,
        'rejected': rejected,
        'bad_residual': bad_residual,
        'torque_box_failed': torque_box_failed,
        'hard_residual': post_res,
        'delta_qp': delta_qp,
        'delta_env': delta_env,
        'deviation': deviation,
    }