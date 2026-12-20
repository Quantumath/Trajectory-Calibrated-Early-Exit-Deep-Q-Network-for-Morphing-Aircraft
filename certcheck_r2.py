"""Trajectory-specific numerical checks (port of certcheck_r2.m).

Recomputes diagnostics for THIS exact trajectory; never loads another
run. Not a proof of untested operating-domain or inter-sample bounds.
Unavailable analytical constants remain NaN.
"""
import math
import os

import numpy as np
from scipy.linalg import solve_lyapunov

from evidence_io import RESULT_DIR, ensure_dirs, save_result, timestamp


def certcheck_r2(S, outfile=None):
    if not isinstance(S, dict) or 'parameters' not in S or 'metrics' not in S \
            or 'n_completed' not in S or 't' not in S or 's' not in S:
        raise ValueError('certcheck_r2 requires the S returned by run_decision_sim.')
    P = S['parameters']
    if outfile is None:
        ensure_dirs()
        outfile = os.path.join(RESULT_DIR, 'r2_certificate')
    if 'source_manifest' not in S:
        raise AssertionError('Trajectory-specific checks require the campaign source manifest.')
    r = {}
    r['source_manifest'] = S['source_manifest']
    r['run_timestamp'] = timestamp()
    r['source_step'] = P['step']
    r['source_T_end'] = P['T_end']
    r['source_envelope_exit'] = S['envelope_exit']
    r['scope'] = ('Trajectory-specific numerical checks only; no global-domain, '
                  'inter-sample, or critic-convergence certification is implied.')
    A = np.block([[-P['k1'] * np.eye(3), np.eye(3)],
                  [-P['gamma_di'] * np.eye(3), np.zeros((3, 3))]])
    # MATLAB lyap(A',eye(6)) solves A'X+XA=-I  <=>  scipy A X + X A' = -I
    r['Po'] = solve_lyapunov(A, np.eye(6))
    ev = np.linalg.eigvalsh(r['Po'])
    r['Co'] = math.sqrt(float(ev.max()) / float(ev.min()))
    r['alpha_o'] = 1.0 / (4.0 * float(ev.max()))
    r['Dbar_body'] = P['Dbar_body']
    r['Dbar_body_dot'] = np.full(3, math.nan)
    r['PoG_norm'] = float(np.linalg.norm(
        r['Po'] @ np.vstack([np.zeros((3, 3)), np.eye(3)]), 2))
    r['rho_d_inf_per_unit_Dbar_body_dot'] = 2 * r['Co'] * r['PoG_norm']
    r['rho_d_inf'] = math.nan
    r['pt_a'] = 2 ** ((1 - 2 * P['r1']) / 4)
    r['pt_b'] = 2 ** ((1 + 2 * P['r1']) / 4)
    # Lemma 1 (corrected): y=V^{r/2} cancels r; bound is Td/sqrt(ab),
    # independent of r1 (ab=sqrt(2) for every r1 in (0,1)).
    r['pt_reach_bound'] = P['Td'] / math.sqrt(r['pt_a'] * r['pt_b'])
    r['rho_g'] = math.nan
    r['pt_formula_bound'] = 1.0 / math.sqrt(r['pt_a'] * r['pt_b'])
    m = S['metrics']
    r['angle_box_residual_max'] = m['dist_residual_max']
    r['complete_body_residual_norm_max'] = math.nan
    r['body_componentwise_box_violations'] = m['dist_box_violation_cycles']
    if S['envelope_exit']:
        r['observed_ez_max'] = math.nan
        r['s_max'] = math.nan
    else:
        r['observed_ez_max'] = float(np.max(S['ez_norm']))
        r['s_max'] = float(np.max(np.sqrt(np.sum(S['s'] ** 2, axis=1))))
    r['delta_s_max'] = m['delta_max']
    if S['envelope_exit']:
        r['s_bound'] = math.nan
        r['envelope_min_clearance'] = math.nan
    else:
        r['s_bound'] = max(float(np.linalg.norm(S['s'][0, :])),
                           math.sqrt(2 * r['delta_s_max'] / P['alpha_h']))
        r['envelope_min_clearance'] = m['min_envelope_clearance']
    r['qp_failed'] = m['qp_failed_cycles']
    r['qp_nonpositive_exit'] = m['qp_nonpositive_exit_cycles']
    r['qp_timeout'] = m['qp_timeout_cycles']
    r['envelope_checks_passed'] = m['envelope_checks_passed']
    r['envelope_certified'] = m['envelope_certified']
    r['certificate_scope'] = m['certificate_scope']
    r['deadline_compliant'] = m['deadline_compliant']
    r['host_deadline_exceeded'] = m['qp_deadline_exceeded_cycles']
    r['critic_excitation_min'] = S['critic_excitation_min']
    r['T_morph'] = m['T_morph']
    r['recovery_inputs'] = {
        'margin_threshold_m0': P['m0'], 'quiet_margin_m_q': math.nan,
        'burst_margin_drop_mu_p': math.nan, 'initial_margin_drop_Delta_0': math.nan,
        'recovery_rate_alpha_m': math.nan, 'burst_count_N_b': math.nan,
        'max_burst_duration_T_b': math.nan, 'nominal_completion_T_nom': math.nan,
    }
    r['initial_recovery_bound'] = math.nan
    r['per_burst_recovery_bound'] = math.nan
    r['completion_bound'] = math.nan
    r['completion_formula'] = ('T0+Tnom+Nb*(Tb_max+Trec), only if all non-full-rate '
                               'intervals lie in the augmented initial/burst windows.')
    a_o = 1.0 / (4.0 * float(ev.max()))
    a_s = P['alpha_h']
    r['smallgain_matrix'] = np.diag([a_o, a_s, math.nan, math.nan])
    r['smallgain_spectral_radius'] = math.nan
    r['smallgain_scope'] = ('The observer/tracking pair is structurally feedforward. '
                            'Full critic/scheduler gains and their spectral radius '
                            'remain unverified, not numerically zero.')
    r['dist_residual_max'] = m['dist_residual_max']
    r['dist_box_margin'] = m['dist_box_margin']
    r['poststep_failed'] = m['poststep_failed_cycles']
    r['poststep_residual_failed'] = m['poststep_residual_failed_cycles']
    r['poststep_delta_s_max'] = m['poststep_delta_s_max']
    if P.get('use_adp'):
        r['nominal_bellman_rms'] = float(np.sqrt(np.mean(S['delta_B'] ** 2)))
        r['executed_bellman_rms'] = float(np.sqrt(np.mean(S['delta_B_exec'] ** 2)))
        r['replay_drift_max'] = m['replay_mismatch_max']
    else:
        r['nominal_bellman_rms'] = math.nan
        r['executed_bellman_rms'] = math.nan
        r['replay_drift_max'] = math.nan
    r['critic_admitted_samples'] = m['critic_admitted_samples']
    r['dist_box_violation_cycles'] = m['dist_box_violation_cycles']
    r['poststep_dist_box_violation_cycles'] = m['poststep_dist_box_violation_cycles']
    r['qp_rejected'] = m['qp_rejected_cycles']
    r['T_settled'] = m['T_settled']
    r['morphing_completed'] = m['morphing_completed']
    r['actuator_settled'] = m['actuator_settled']
    r['empirical_success'] = m['empirical_success']
    if S['envelope_exit']:
        r['failure_reason'] = S['failure_reason']
        r['failed_time'] = S['failed_time']
    else:
        r['failure_reason'] = ''
        r['failed_time'] = math.nan
    save_result(outfile, r=r)
    print('R2 trajectory-specific checks saved; unavailable constants are NaN.')
    return r