"""One full run of the decision-driven two-layer architecture.

Python port of run_decision_sim.m (851 lines). Returns dict S with all
histories + metrics. Modes via P flags:
    use_scheduler=False -> fixed morphing program
    use_qp=False        -> clipping instead of CBF-QP
    use_gating=False    -> g=1 always
    use_observer=False  -> dhat=0
    use_adp=False       -> uc=0 (production default)

Time semantics: rows use t_start=t_k for nominal/current/QP inputs and
the applied ZOH rate v_zoh; x, cmd, theta, lambda and poststep fields
are at t_end=t_{k+1}. v_next_end is the pre-update rate at t_{k+1}.
"""
import math
import time as _time
from datetime import datetime

import numpy as np

from dec_params import dec_params, copy_params
from model_dynamic_dec import model_dynamic_dec
from ptfdo_step import ptfdo_step, new_observer
from cbf_qp_filter import cbf_qp_filter, effectiveness_bounds
from cbf_residual_eval import cbf_residual_eval
from qp_last_iterate_accept import qp_last_iterate_accept
from scheduler_step import scheduler_step
from scheduler_rg import scheduler_rg
from critic_step import critic_step, new_critic, project_nominal_policy

DTR = math.pi / 180.0
RTD = 180.0 / math.pi


# ---------------------------------------------------------------- helpers
def attitude_jacobian(gam, phi, psi):
    return np.array([
        [1.0, math.tan(phi) * math.sin(gam), math.tan(phi) * math.cos(gam)],
        [0.0, math.cos(gam), -math.sin(gam)],
        [0.0, math.sin(gam) / math.cos(phi), math.cos(gam) / math.cos(phi)],
    ])


def attitude_jacobian_dot(gam, phi, psi, w):
    p, q, r = w
    dg = p + math.tan(phi) * (math.cos(gam) * r + math.sin(gam) * q)
    dp = math.cos(gam) * q - math.sin(gam) * r
    sec2 = 1.0 / math.cos(phi) ** 2
    R12d = sec2 * math.sin(gam) * dp + math.tan(phi) * math.cos(gam) * dg
    R13d = sec2 * math.cos(gam) * dp - math.tan(phi) * math.sin(gam) * dg
    R22d = -math.sin(gam) * dg
    R23d = -math.cos(gam) * dg
    R32d = (math.cos(gam) * dg * math.cos(phi)
            + math.sin(gam) * math.sin(phi) * dp) / math.cos(phi) ** 2
    R33d = (-math.sin(gam) * dg * math.cos(phi)
            + math.cos(gam) * math.sin(phi) * dp) / math.cos(phi) ** 2
    return np.array([[0.0, R12d, R13d],
                     [0.0, R22d, R23d],
                     [0.0, R32d, R33d]])


def guidance_profile(t):
    """Original guidance profile (m_fnProgAngCalc_NEW), rad & rad/s."""
    if t <= 8.5:
        phi_d, dphi = 1.0, 0.0
    elif t <= 10.5:
        phi_d, dphi = 1.0 + 1.5 * (t - 8.5), 1.0
    elif t <= 15.5:
        phi_d, dphi = 4.0, 0.0
    elif t <= 18.0:
        phi_d, dphi = 4.0 - 1.0 * (t - 15.5), -1.0
    else:
        phi_d, dphi = 1.5, 0.0
    if t <= 3.5:
        gam_d, dgam = 0.0, 0.0
    elif t <= 8.0:
        gam_d, dgam = -2.0 * (t - 3.5), -2.0
    elif t <= 18.0:
        gam_d, dgam = -9.0, 0.0
    elif t <= 20.0:
        gam_d, dgam = -9.0 + 1.0 * (t - 18.0), 1.0
    else:
        gam_d, dgam = -5.0, 0.0
    cmd = np.array([gam_d, phi_d, 0.0]) * DTR
    dcmd = np.array([dgam, dphi, 0.0]) * DTR
    return cmd, dcmd


def plant_drift(t, x, P):
    """Known drift and complete residual EXCLUDING E*u (both at zero torque)."""
    P0 = copy_params(P)
    P0['inertia_scale'] = P['inertia_known']
    P0['u_applied'] = np.zeros(3)
    Pt = copy_params(P)
    Pt['u_applied'] = np.zeros(3)
    fknown, _ = model_dynamic_dec(t, x, P0)
    ftrue, _ = model_dynamic_dec(t, x, Pt)
    Dd = ftrue[3:6] - fknown[3:6]
    RR = attitude_jacobian(x[0], x[1], x[2])
    Rd = attitude_jacobian_dot(x[0], x[1], x[2], x[3:6])
    Fd = RR @ fknown[3:6] + Rd @ x[3:6]
    return Fd, Dd


def cbf_residuals(u, u_nom, s_eff, drift, Cenv, P):
    return cbf_residual_eval(u, u_nom, s_eff, drift, Cenv,
                             P['emin'], P['emax'], P['qp_residual_tol'])


def actuator_rate_map(command, previous, P):
    """Actual next ZOH rate: one Euler lag update followed by physical slew."""
    dt = P['step']
    if P['tau_m'] > 0:
        lag = previous + dt * (command - previous) / P['tau_m']
    else:
        lag = command
    return max(0.0, min(previous + P['v_rate_max'] * dt,
                        max(previous - P['v_rate_max'] * dt, lag)))


def braking_command(previous, P):
    if P['tau_m'] > 0:
        return previous - P['v_rate_max'] * P['tau_m']
    return 0.0


def stopping_distance(v0, P):
    """Exact finite distance under maximal physical deceleration."""
    v = max(0.0, v0)
    d = 0.0
    dt = P['step']
    for _ in range(10000):
        if v == 0:
            break
        d += dt * v
        v = actuator_rate_map(braking_command(v, P), v, P)
    if v != 0:
        raise AssertionError('Actuator stopping-distance iteration did not terminate.')
    return d


def successor_stoppable(theta, v, P):
    remaining_next = P['theta_f'] - theta - P['step'] * v
    vnext = actuator_rate_map(braking_command(v, P), v, P)
    tol = 1e-9
    return (remaining_next >= -tol
            and stopping_distance(vnext, P) <= remaining_next + tol)


def safe_actuator_command(theta, previous, requested, P):
    """Largest feasible command under the exact lag/slew map."""
    dt = P['step']
    remaining = P['theta_f'] - theta
    tol = 1e-9
    if P['tau_m'] > 0:
        r = dt / P['tau_m']
        c = 1.0 - r
    else:
        r, c = 1.0, 0.0
    v_land = remaining / dt
    if (remaining >= 0 and v_land <= previous + P['v_rate_max'] * dt
            and v_land <= P['v_rate_max'] * dt):
        q = (v_land - c * previous) / r
        vq = actuator_rate_map(q, previous, P)
        if abs(vq - v_land) <= 1e-12 and successor_stoppable(theta, vq, P):
            return q
    if remaining <= tol:
        if remaining == 0 and previous == 0:
            return 0.0
        return braking_command(previous, P)
    if successor_stoppable(theta, actuator_rate_map(requested, previous, P), P):
        return requested
    lo = braking_command(previous, P)
    hi = max(lo, requested)
    if not successor_stoppable(theta, actuator_rate_map(lo, previous, P), P):
        raise RuntimeError('No feasible maximal-braking successor: rem=%g v=%g.'
                           % (remaining, previous))
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if successor_stoppable(theta, actuator_rate_map(mid, previous, P), P):
            lo = mid
        else:
            hi = mid
    return lo - 1e-6 * max(1.0, abs(lo))


def prctile(a, p):
    """MATLAB prctile: linear interpolation at (i-0.5)/n quantile positions."""
    x = np.sort(np.asarray(a, dtype=float).ravel())
    n = x.size
    if n == 0:
        return math.nan
    if n == 1:
        return float(x[0])
    pos = np.clip(p / 100.0 * n + 0.5, 1.0, float(n))
    lo = int(math.floor(pos))
    frac = pos - lo
    if lo >= n:
        return float(x[-1])
    return float(x[lo - 1] + frac * (x[lo] - x[lo - 1]))


def incomplete_metrics(t, xi, P, n):
    """Complete failure record; failed runs stay distinguishable."""
    M = {
        'rmse': np.full(3, math.nan), 'iae': np.full(3, math.nan),
        'env_violation': math.nan, 'sat_dwell': math.nan,
        'TV_u': np.full(3, math.nan),
        'T_morph': math.nan, 'T_settled': math.nan,
        'morphing_completed': False, 'actuator_settled': False,
        'qp_time_ms': math.nan, 'qp_time_max_ms': math.nan,
        'qp_time_p99_ms': math.nan, 'gate_off_frac': math.nan,
        'delta_active_frac': math.nan, 'delta_max': math.nan,
        'delta_env_max': math.nan, 'qp_failed_cycles': math.nan,
        'qp_timeout_cycles': math.nan, 'qp_deadline_exceeded_cycles': math.nan,
        'deadline_compliant': False, 'qp_iteration_limit_cycles': math.nan,
        'envelope_checks_passed': False, 'envelope_certified': False,
        'certificate_scope': 'Not evaluated: early envelope exit.',
        'poststep_failed_cycles': math.nan,
        'poststep_residual_failed_cycles': math.nan,
        'current_cbf_failed_cycles': math.nan,
        'current_cbf_failed_axis': np.full(3, math.nan),
        'poststep_delta_s_max': math.nan,
        'dist_residual_max': math.nan, 'dist_box_margin': math.nan,
        'qp_nonpositive_exit_cycles': math.nan,
        'qp_hard_residual_failed_cycles': math.nan,
        'qp_torque_box_failed_cycles': math.nan,
        'min_envelope_clearance': math.nan,
        'critic_excitation_min': math.nan, 'replay_mismatch_max': math.nan,
        'critic_admitted_samples': 0,
        'sat_morph_overlap': math.nan, 'sat_morph_moving_overlap': math.nan,
        'sat_morph_paused_overlap': math.nan,
        'rmse_ss': np.full(3, math.nan), 'burst_peak': math.nan,
        'burst_iae': np.full(3, math.nan), 'qp_rejected_cycles': math.nan,
        'dist_box_violation_cycles': math.nan,
        'poststep_dist_box_violation_cycles': math.nan,
        'empirical_success': False, 'envelope_exit': True,
        'failed_time': t, 'failed_ratio': np.asarray(xi).copy(),
        'n_completed': n, 'step': P['step'],
    }
    return M


def trim_failed_trajectory(S, n):
    """Keep only executed samples; preallocated future zeros are not evidence."""
    if n + 1 <= S['u_app'].shape[0]:
        S['failed_torque'] = S['u_app'][n, :].copy()
        S['failed_qp_rejected'] = bool(S['qp_rejected'][n])
        S['failed_qp_torque_box'] = bool(S['qp_torque_box_failed'][n])
    else:
        S['failed_torque'] = np.full(3, math.nan)
        S['failed_qp_rejected'] = False
        S['failed_qp_torque_box'] = False
    for key in list(S.keys()):
        if key.startswith('failed_'):
            continue
        v = S[key]
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] > n \
                and v.shape[1] in (1, 3, 6):
            S[key] = v[:n, :].copy()
    return S


def P_u_prev(S, k):
    """k is 1-based like MATLAB."""
    if k <= 1:
        return np.zeros(3)
    return S['u_app'][k - 2, :].copy()


def _timestamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


# ---------------------------------------------------------------- main run
def run_decision_sim(P=None):
    if P is None:
        P = dec_params()
    P = copy_params(P)
    dt = P['step']
    N = int(round(P['T_end'] / dt))

    x = np.asarray(P['x0'], dtype=float).reshape(6).copy()
    theta = 0.0
    O = new_observer(P)
    O['Z'] = x[3:6].copy()
    C = new_critic(P)

    S = {}
    S['envelope_exit'] = False
    S['parameters'] = P
    S['controller_inertia_scale'] = P['inertia_known']
    S['plant_inertia_scale'] = P['inertia_scale']
    S['t'] = (np.arange(1, N + 1) * dt).reshape(N, 1)
    S['t_start'] = (np.arange(N) * dt).reshape(N, 1)
    S['time_semantics'] = (
        'Rows use t_start=t_k for nominal/current/QP inputs and applied ZOH '
        'rate v_zoh; x, cmd, theta, lambda and poststep fields are at '
        't_end=t_{k+1}. v_next_end is the pre-update rate at t_{k+1}; '
        'v_zoh on the following row is the next decided rate.')

    def Z(n, k, fill=0.0):
        return np.full((n, k), fill)

    S['x'] = Z(N, 6); S['cmd'] = Z(N, 3); S['cmd_raw'] = Z(N, 3)
    S['u_nom'] = Z(N, 3, math.nan); S['u_app'] = Z(N, 3, math.nan)
    S['theta'] = Z(N, 1); S['v'] = Z(N, 1); S['margin'] = Z(N, 1)
    S['v_next'] = Z(N, 1); S['actuator_stopped'] = np.zeros((N, 1), bool)
    S['v_cmd'] = Z(N, 1)
    S['scheduler_v_cmd'] = Z(N, 1)
    S['dhat'] = Z(N, 3); S['dhat_body'] = Z(N, 3); S['Dtrue'] = Z(N, 3)
    S['dist_residual'] = Z(N, 1); S['dist_residual_body'] = Z(N, 3)
    S['dist_box_violation'] = np.zeros((N, 1), bool)
    S['poststep_dist_box_violation'] = np.zeros((N, 1), bool)
    S['delta_qp'] = Z(N, 1, math.nan); S['delta_env'] = Z(N, 3, math.nan)
    S['qp_status'] = Z(N, 1, math.nan); S['qp_exit_status'] = Z(N, 1, math.nan)
    S['qp_timeout'] = np.zeros((N, 1), bool)
    S['qp_deadline_exceeded'] = np.zeros((N, 1), bool)
    S['qp_iteration_limit'] = np.zeros((N, 1), bool)
    S['qp_rejected'] = np.zeros((N, 1), bool)
    S['qp_hard_residual_failed'] = np.zeros((N, 1), bool)
    S['qp_torque_box_failed'] = np.zeros((N, 1), bool)
    S['current_cbf_failed_axis'] = np.zeros((N, 3), bool)
    S['dev'] = Z(N, 1); S['gate'] = Z(N, 1)
    S['Wnorm'] = Z(N, 1); S['s'] = Z(N, 3); S['z_ppc'] = Z(N, 3)
    S['lam'] = Z(N, 3); S['qp_time'] = Z(N, 1)
    S['qp_current_perf_raw'] = Z(N, 1, math.nan)
    S['qp_held_perf_raw'] = Z(N, 1, math.nan)
    S['qp_zero_torque_perf_raw'] = Z(N, 1, math.nan)
    S['qp_warmup_s'] = math.nan
    S['run_timestamp'] = _timestamp()

    if P['use_qp'] and P['qp_warmup']:
        Cw = {'B': np.eye(3), 'A': np.eye(3), 'b': -np.ones(3)}
        Pw = copy_params(P)
        Pw['emin'] = -0.2 * np.ones(3)
        Pw['emax'] = 0.2 * np.ones(3)
        tw = _time.perf_counter()
        cbf_qp_filter(np.zeros(3), np.ones(3), 1.0, Pw, Cw)
        S['qp_warmup_s'] = _time.perf_counter() - tw

    S['delta_B'] = Z(N, 1)
    S['delta_B_exec'] = Z(N, 1)
    S['critic_sigma'] = Z(N, 1); S['u_policy'] = Z(N, 3)
    S['replay_mismatch'] = Z(N, 1); S['replay_size'] = Z(N, 1)
    S['critic_excitation_min'] = math.nan
    S['critic_excitation_trace'] = Z(N, 1, math.nan)
    S['replay_admitted'] = np.zeros((N, 1), bool)
    S['solver_status'] = Z(N, 1)
    S['poststep_residual'] = Z(N, 1, math.nan)
    S['poststep_envelope_residual'] = Z(N, 1, math.nan)
    S['poststep_delta_s'] = Z(N, 1, math.nan)
    S['cycle_checks_passed'] = np.zeros((N, 1), bool)
    S['ez_norm'] = Z(N, 1)

    J = np.diag(np.array([P['Ix'], P['Iy'], P['Iz']]) * P['inertia_known'])
    Jinv = np.linalg.inv(J)
    dcmd_f = np.zeros(3)
    cmd_f = np.asarray(P['x0'][:3]) - np.array([5.0, 5.0, 2.0]) * DTR
    v_act = 0.0
    P['theta'] = theta
    P['v'] = v_act

    box_violation_before_exit = False
    for k in range(1, N + 1):
        i = k - 1
        t = i * dt

        cmd, dcmd = guidance_profile(t)
        ddcmd = (dcmd - dcmd_f) / P['tau_ff']
        x1 = x[0:3] - cmd_f
        RR = attitude_jacobian(x[0], x[1], x[2])
        RRdot = attitude_jacobian_dot(x[0], x[1], x[2], x[3:6])
        x2 = RR @ x[3:6] - dcmd_f

        # ---- exact PPC transformation; no fictitious clipping ----
        lam = (P['lam0'] - P['lam_inf']) * math.exp(-P['beta_i'] * t) + P['lam_inf']
        dlam = -P['beta_i'] * (P['lam0'] - P['lam_inf']) * math.exp(-P['beta_i'] * t)
        xi = x1 / lam
        if np.any(np.abs(xi) >= 1):
            S['envelope_exit'] = True
            S['failed_time'] = t
            S['failed_state'] = x.copy()
            S['failed_command'] = cmd_f.copy()
            S['failed_ratio'] = xi.copy()
            S['failure_reason'] = 'PPC envelope reached'
            S['t_end_actual'] = t
            S = trim_failed_trajectory(S, k - 1)
            S['metrics'] = incomplete_metrics(t, xi, P, k - 1)
            S['n_completed'] = k - 1
            if box_violation_before_exit:
                S['failure_reason'] = ('PPC envelope reached after a post-step '
                                       'torque-box violation.')
            return S
        z = np.arctanh(xi)
        h_diag = 1.0 / (lam * (1.0 - xi ** 2))
        H = np.diag(h_diag)
        s = P['c_ppc'] * z + x2

        # ---- known drift ----
        gam, phi = x[0], x[1]
        p, q, r = x[3], x[4], x[5]
        w = x[3:6]
        Ix, Iy, Iz = P['Ix'], P['Iy'], P['Iz']
        Ifen = Ix * Iz
        F_body = np.array([
            -q * r * (Iz * (Iz - Iy)) / Ifen,
            ((Iz - Ix) * p * r) / Iy,
            (Ix * (Ix - Iy)) * p * q / Ifen,
        ])
        S0x_est = P['S0x_base'] + P['S0x_theta'] * (theta / P['theta_f'])
        arm_est = S0x_est * P['M0'] + 2 * P['S1x'] * P['M1']
        M_SG_est = P['S0x_est_scale'] * 9.8 * np.array([
            0.0,
            -arm_est * math.cos(phi) * math.cos(gam),
            arm_est * math.cos(phi) * math.sin(gam),
        ])
        F_body_est = F_body + Jinv @ M_SG_est
        F_est = RR @ F_body_est
        B_eff = RR @ Jinv
        s_eff = B_eff.T @ s

        # ---- observer (body-rate space) ----
        if P['use_observer']:
            O = ptfdo_step(O, w, F_body_est, Jinv @ P_u_prev(S, k), P, dt, t)
            dhat = RR @ O['dhat']
        else:
            dhat = np.zeros(3)

        # ---- PPC robust backbone + ADP nominal decision ----
        zdot = H @ (x2 - xi * dlam)
        A_dyn = F_est + RRdot @ x[3:6] + P['c_ppc'] * zdot - ddcmd
        sig_s = np.abs(s) ** P['alpha0'] * np.sign(s)
        u_back = -np.linalg.pinv(B_eff) @ (A_dyn + dhat + P['Ks'] * sig_s)
        if P['use_adp']:
            u_adp = np.linalg.pinv(B_eff) @ C['uc']
        else:
            u_adp = np.zeros(3)
        u_nom = project_nominal_policy(u_back, u_adp, P)

        # ---- B5: back-calculation anti-windup ----
        if P['use_aw'] and k > 1:
            u_prev_app = S['u_app'][i - 1, :]
            u_prev_nom = S['u_nom'][i - 1, :]
            excess = u_prev_app - u_prev_nom
            O['eta'] = O['eta'] + (dt / P['Tt_aw']) * (
                np.ones((P['m_fuzzy'], 1)) @ (Jinv @ excess)[None, :]
            ) / P['m_fuzzy']

        # ---- supervisory decision: morphing rate ----
        if t < P['t_start']:
            v = 0.0
            m = P['u_max'] - float(np.max(np.abs(u_nom))) - P['eps_h']
        elif P['sched_mode'] == 'rg':
            v, m = scheduler_rg(theta, u_nom, P)
        elif P['use_scheduler']:
            v, m, _ = scheduler_step(theta, u_nom, P)
        else:
            v = P['v_nom'] * (1.0 if theta < P['theta_f'] else 0.0)
            m = P['u_max'] - float(np.max(np.abs(u_nom))) - P['eps_h']

        # ---- morphing actuator dynamics (C8) ----
        S['scheduler_v_cmd'][i, 0] = v
        v_cmd = v
        if P['tau_m'] < 0 or (0 < P['tau_m'] < dt):
            raise ValueError('tau_m=%g must be zero or at least the Euler step %g.'
                             % (P['tau_m'], dt))
        if theta >= P['theta_f']:
            v_cmd = 0.0
        v_previous = v_act
        if math.isfinite(P['v_rate_max']):
            v_cmd = safe_actuator_command(theta, v_previous, v_cmd, P)
            v_act = actuator_rate_map(v_cmd, v_previous, P)
            if not successor_stoppable(theta, v_act, P):
                raise AssertionError(
                    'No stoppable actuator successor: t=%g rem=%g vprev=%g v=%g.'
                    % (t, P['theta_f'] - theta, v_previous, v_act))
            S['v_cmd'][i, 0] = v_cmd
        else:
            if P['tau_m'] != 0:
                raise ValueError('A lagged actuator requires a finite slew limit.')
            v_act = min(max(v_cmd, 0.0), max(P['theta_f'] - theta, 0.0) / dt)
            v_cmd = v_act
            S['v_cmd'][i, 0] = v_cmd
        v_act = max(v_act, 0.0)
        theta_act = theta
        v = v_act

        # ---- execution decision: robust CBF-QP or clipping ----
        P['theta'] = theta_act
        P['v'] = v_act
        _, Dd_current = plant_drift(t, x, P)
        S['dist_residual_body'][i, :] = Dd_current
        S['dist_residual'][i, 0] = float(np.max(np.abs(RR.T @ Dd_current)))
        S['dist_box_violation'][i, 0] = bool(np.any(np.abs(Dd_current) > P['Dbar_body']))

        cmd_next = cmd_f + dt * dcmd_f
        dcmd_next = dcmd_f + dt * (dcmd - dcmd_f) / P['tau_ff']
        kr = np.asarray(P['inertia_range']) / P['inertia_known']
        P['emin'] = np.full(3, 1.0 / kr.max() - 1.0)
        P['emax'] = np.full(3, 1.0 / kr.min() - 1.0)
        C0s = float(np.abs(RR.T @ s) @ P['Dbar_body'])
        C0e = 2.0 * np.abs(x1) * (np.abs(RR) @ P['Dbar_body'])
        Cenv = {'B': B_eff, 'A': 2.0 * np.diag(x1) @ B_eff, 'b': None}

        if P['use_qp']:
            tic_qp = _time.perf_counter()
            drift_proj = float(s @ A_dyn) + C0s + P['alpha_h'] / 2.0 * float(s @ s)
            ddlam = P['beta_i'] ** 2 * (P['lam0'] - P['lam_inf']) * math.exp(-P['beta_i'] * t)
            Cenv['b'] = (-2.0 * x1 * (F_est + RRdot @ x[3:6] - ddcmd) - C0e
                         - 2.0 * x2 ** 2 + 2.0 * dlam ** 2 + 2.0 * lam * ddlam
                         + 2.0 * P['ke1'] * lam * dlam - 2.0 * P['ke1'] * x1 * x2
                         + P['ke2'] * (lam ** 2 - x1 ** 2))
            drift_tight = drift_proj
            u_qc, delta_qp, dev, delta_env, qp_status, qp_iter = cbf_qp_filter(
                u_nom, s_eff, drift_tight, P, Cenv)
            S['qp_time'][i, 0] = _time.perf_counter() - tic_qp
            qp_exit_status = qp_status
            forced = (P['force_overrun_cycles'] > 0
                      and P['overrun_start'] <= t
                      < P['overrun_start'] + P['force_overrun_cycles'] * P['step'])
            S['qp_deadline_exceeded'][i, 0] = forced or S['qp_time'][i, 0] > P['step']
            overrun = forced or (P['enforce_deadline'] and S['qp_time'][i, 0] > P['step'])
            S['qp_timeout'][i, 0] = overrun
            S['qp_iteration_limit'][i, 0] = qp_iter >= P['qp_max_iter']
            S['solver_status'][i, 0] = qp_iter
            acceptance = qp_last_iterate_accept(u_qc, u_nom, s_eff, drift_tight,
                                                Cenv, P, overrun)
            rejected = acceptance['rejected']
            S['qp_torque_box_failed'][i, 0] = acceptance['torque_box_failed']
            S['qp_rejected'][i, 0] = rejected
            S['qp_iteration_limit'][i, 0] = (S['qp_iteration_limit'][i, 0]
                                             or (math.isfinite(qp_exit_status)
                                                 and qp_exit_status == 0))
            S['qp_hard_residual_failed'][i, 0] = acceptance['bad_residual']
            if rejected:
                u_app = P_u_prev(S, k)
                qp_status = -200 - float(overrun) - 3.0 * float(acceptance['bad_residual'])
            else:
                u_app = u_qc
            delta_qp, delta_env, dev, post_res = cbf_residuals(
                u_app, u_nom, s_eff, drift_tight, Cenv, P)[:4]
            _, _, _, _, current_raw = cbf_residuals(
                u_app, u_nom, s_eff, drift_tight, Cenv, P)
            S['qp_current_perf_raw'][i, 0] = current_raw
            S['current_cbf_failed_axis'][i, :] = (
                ~np.isfinite(delta_env) | (delta_env > P['qp_residual_tol']))
            u_hold = P_u_prev(S, k)
            _, _, _, _, held_raw = cbf_residuals(u_hold, u_nom, s_eff,
                                                 drift_tight, Cenv, P)
            S['qp_held_perf_raw'][i, 0] = held_raw
            _, _, _, _, zero_raw = cbf_residuals(np.zeros(3), u_nom, s_eff,
                                                 drift_tight, Cenv, P)
            S['qp_zero_torque_perf_raw'][i, 0] = zero_raw
            S['poststep_residual'][i, 0] = 0.0  # superseded by post-integration test
        else:
            u_app = np.clip(u_nom, -P['u_max'], P['u_max'])
            delta_qp = math.nan
            delta_env = np.full(3, math.nan)
            qp_status = -101
            qp_exit_status = math.nan
            rejected = False
            S['poststep_envelope_residual'][i, 0] = math.nan
            dev = float(np.linalg.norm(u_app - u_nom))
            S['poststep_residual'][i, 0] = math.nan

        # ---- learning gate decision ----
        if P['use_gating']:
            gate = 1.0 if (not rejected and dev <= P['eps_g']) else P['g_min']
        else:
            gate = 1.0

        # ---- policy-consistent critic update ----
        if P['use_adp']:
            sdot_est = A_dyn + B_eff @ u_app + dhat
            if P['use_qp']:
                drift_critic = drift_tight
            else:
                drift_critic = float(s @ A_dyn) + C0s + P['alpha_h'] / 2.0 * float(s @ s)
            C = critic_step(C, s, sdot_est, u_app, P, dt, gate, u_back,
                            B_eff, A_dyn + dhat, s_eff, drift_critic)
            S['critic_sigma'][i, 0] = C['sigma_last']
            S['u_policy'][i, :] = u_adp
            S['replay_mismatch'][i, 0] = C['replay_mismatch_max']
            S['replay_size'][i, 0] = C['n_buf']
            S['replay_admitted'][i, 0] = C['last_replay_admitted']
            S['delta_B'][i, 0] = C['delta_B_last']
            S['delta_B_exec'][i, 0] = C['delta_B_exec_last']

        # ---- plant step (RK4); a torque-box violation aborts, never repaired ----
        if (not np.all(np.isfinite(u_app))) or np.any(np.abs(u_app) > P['u_max']):
            box_violation_before_exit = True
            S['u_app'][i, :] = u_app
            S['qp_torque_box_failed'][i, 0] = True
            S['qp_rejected'][i, 0] = True
            S['torque_box_failure_time'] = t
            S['envelope_exit'] = True
            S['failed_time'] = t
            S['failed_state'] = x.copy()
            S['failed_command'] = cmd_f.copy()
            S['failed_ratio'] = x1 / lam
            S['failure_reason'] = 'Physical torque-box violation; run stopped.'
            S['t_end_actual'] = t
            S['n_completed'] = k - 1
            S = trim_failed_trajectory(S, k - 1)
            S['metrics'] = incomplete_metrics(t, S['failed_ratio'], P, k - 1)
            return S
        P['u_applied'] = u_app
        f1, _ = model_dynamic_dec(t, x, P)
        f2, _ = model_dynamic_dec(t + dt / 2, x + dt / 2 * f1, P)
        f3, _ = model_dynamic_dec(t + dt / 2, x + dt / 2 * f2, P)
        f4, _ = model_dynamic_dec(t + dt, x + dt * f3, P)
        x = x + dt / 6 * (f1 + 2 * f2 + 2 * f3 + f4)
        _, Dtrue = model_dynamic_dec(t + dt, x, P)
        lamin = (P['lam0'] - P['lam_inf']) * math.exp(-P['beta_i'] * (t + dt)) + P['lam_inf']

        if P['use_qp']:
            # One-step ZOH endpoint diagnostic at the actual next state.
            Rn = attitude_jacobian(x[0], x[1], x[2])
            x1n = x[0:3] - cmd_next
            x2n = Rn @ x[3:6] - dcmd_next
            dlamin = -P['beta_i'] * (P['lam0'] - P['lam_inf']) * math.exp(-P['beta_i'] * (t + dt))
            ddlamin = P['beta_i'] ** 2 * (P['lam0'] - P['lam_inf']) * math.exp(-P['beta_i'] * (t + dt))
            if np.any(np.abs(x1n) >= lamin):
                S['poststep_residual'][i, 0] = math.inf
                S['poststep_envelope_residual'][i, 0] = math.inf
            else:
                xin = x1n / lamin
                zn = np.arctanh(xin)
                Hn = np.diag(1.0 / (lamin * (1.0 - xin ** 2)))
                sn = P['c_ppc'] * zn + x2n
                zdn = Hn @ (x2n - xin * dlamin)
                Fdn, Ddn = plant_drift(t + dt, x, P)
                Adn = Fdn + P['c_ppc'] * zdn - dcmd_next
                dpn = (float(sn @ Adn)
                       + float(np.abs(Rn.T @ sn) @ P['Dbar_body'])
                       + P['alpha_h'] / 2.0 * float(sn @ sn))
                Cbn = (-2.0 * x1n * (Fdn - dcmd_next)
                       - 2.0 * np.abs(x1n) * (np.abs(Rn) @ P['Dbar_body'])
                       - 2.0 * x2n ** 2 + 2.0 * dlamin ** 2
                       + 2.0 * lamin * ddlamin + 2.0 * P['ke1'] * lamin * dlamin
                       - 2.0 * P['ke1'] * x1n * x2n
                       + P['ke2'] * (lamin ** 2 - x1n ** 2))
                Bn = Rn @ Jinv
                Can = 2.0 * np.diag(x1n) @ Bn
                dsn, den, _, resn, _ = cbf_residuals(
                    u_app, u_nom, Bn.T @ sn, dpn,
                    {'b': Cbn, 'A': Can, 'B': Bn}, P)
                S['poststep_envelope_residual'][i, 0] = resn
                S['poststep_dist_box_violation'][i, 0] = bool(
                    np.any(np.abs(Ddn) > P['Dbar_body']))
                S['poststep_residual'][i, 0] = max(dsn, resn)
                S['poststep_delta_s'][i, 0] = dsn

        # advance actuator coordinate for the next cycle
        theta = theta_act + v_act * dt
        if theta >= P['theta_f'] and not math.isfinite(P['v_rate_max']):
            v_act = 0.0
        if math.isfinite(P['v_rate_max']):
            if theta > P['theta_f'] + 1e-9:
                raise AssertionError(
                    'Finite-slew actuator overshot the target: t=%g remaining=%g vprev=%g v=%g.'
                    % (t, P['theta_f'] - theta_act, v_previous, v_act))

        # ---- log ----
        S['x'][i, :] = x
        S['cmd'][i, :] = cmd_next
        S['cmd_raw'][i, :] = cmd
        S['u_nom'][i, :] = u_nom
        S['u_app'][i, :] = u_app
        S['theta'][i, 0] = theta
        S['v'][i, 0] = v
        S['margin'][i, 0] = m
        S['v_next'][i, 0] = math.nan
        S['dhat'][i, :] = dhat
        S['dhat_body'][i, :] = O['dhat']
        S['Dtrue'][i, :] = Dtrue
        S['delta_qp'][i, 0] = delta_qp
        S['delta_env'][i, :] = delta_env
        S['qp_status'][i, 0] = qp_status
        S['dev'][i, 0] = dev
        S['gate'][i, 0] = gate
        S['Wnorm'][i, 0] = float(np.linalg.norm(C['Wc']))
        S['s'][i, :] = s
        S['z_ppc'][i, :] = z
        if C['n_buf'] > 0:
            Bs = C['buf_sigma'][:, :C['n_buf']]
            Phi = Bs @ Bs.T / C['n_buf']
            S['critic_excitation_trace'][i, 0] = float(np.min(np.linalg.eigvalsh(Phi)))
        S['ez_norm'][i, 0] = float(np.linalg.norm(O['ez']))
        S['lam'][i, :] = lamin
        S['qp_exit_status'][i, 0] = qp_exit_status
        dcmd_f = dcmd_next
        cmd_f = cmd_next

    # ---- reconstruct next-step rate (export quantity, no extra plant step) ----
    if N > 0 and math.isfinite(P['v_rate_max']):
        theta_at_start = np.concatenate([[0.0], S['theta'][:-1, 0]])
        rate_at_start = np.concatenate([[P['v']], S['v'][:-1, 0]])
        for kk in range(N - 1):
            requested = S['scheduler_v_cmd'][kk + 1, 0]
            if theta_at_start[kk + 1] >= P['theta_f']:
                requested = 0.0
            command = safe_actuator_command(theta_at_start[kk + 1],
                                            rate_at_start[kk + 1], requested, P)
            S['v_next'][kk, 0] = actuator_rate_map(command, rate_at_start[kk + 1], P)
            if abs(S['v_next'][kk, 0] - S['v'][kk + 1, 0]) > 1e-10:
                raise AssertionError('Actuator next-rate timestamp differs from the next sample.')
        last_command = safe_actuator_command(S['theta'][-1, 0], S['v'][-1, 0], 0.0, P)
        S['v_next'][-1, 0] = actuator_rate_map(last_command, S['v'][-1, 0], P)
    else:
        S['v_next'] = S['v'].copy()
        S['v_next'][S['theta'][:, 0] >= P['theta_f'], 0] = 0.0
    S['actuator_stopped'] = ((np.abs(S['theta'][:, 0] - P['theta_f']) <= 1e-8)
                             & (S['v_next'][:, 0] <= 1e-8)).reshape(N, 1)

    # ---- metrics ----
    S['n_completed'] = N
    S['t_end_actual'] = float(S['t'][-1, 0])
    err = (S['x'][:, 0:3] - S['cmd']) * RTD
    M = {}
    M['rmse'] = np.sqrt(np.mean(err ** 2, axis=0))
    M['iae'] = np.mean(np.abs(err), axis=0) * P['T_end']
    M['env_violation'] = float(np.mean(np.any(
        np.abs(S['x'][:, 0:3] - S['cmd']) > S['lam'], axis=1)))
    M['sat_dwell'] = float(np.mean(np.any(
        np.abs(S['u_app']) >= 0.999 * P['u_max'], axis=1)))
    M['TV_u'] = np.sum(np.abs(np.diff(S['u_app'], axis=0)), axis=0)
    idx_done = np.flatnonzero(S['theta'][:, 0] >= P['theta_f'] - 1e-6)
    M['T_morph'] = (float(S['t'][idx_done[0], 0]) - P['t_start']
                    if idx_done.size else math.inf)
    idx_stopped = np.flatnonzero(S['actuator_stopped'][:, 0])
    M['T_settled'] = (float(S['t'][idx_stopped[0], 0]) - P['t_start']
                      if idx_stopped.size else math.inf)
    M['morphing_completed'] = math.isfinite(M['T_morph'])
    M['actuator_settled'] = math.isfinite(M['T_settled'])
    qpt = S['qp_time'][S['qp_time'][:, 0] > 0, 0] * 1000.0
    if qpt.size == 0:
        M['qp_time_ms'] = math.nan
        M['qp_time_max_ms'] = math.nan
        M['qp_time_p99_ms'] = math.nan
    else:
        M['qp_time_ms'] = float(np.mean(qpt))
        M['qp_time_max_ms'] = float(np.max(qpt))
        M['qp_time_p99_ms'] = prctile(qpt, 99)
    M['gate_off_frac'] = float(np.mean(S['gate'][:, 0] < 1))
    M['delta_active_frac'] = float(np.mean(S['delta_qp'][:, 0] > 1e-6))
    M['delta_max'] = float(np.max(S['delta_qp']))
    M['delta_env_max'] = float(np.max(S['delta_env']))
    if P['use_qp']:
        M['qp_failed_cycles'] = int(np.sum(S['qp_status'][:, 0] <= 0))
        M['qp_nonpositive_exit_cycles'] = int(np.sum(S['qp_exit_status'][:, 0] <= 0))
    else:
        M['qp_failed_cycles'] = math.nan
        M['qp_nonpositive_exit_cycles'] = math.nan
    M['qp_rejected_cycles'] = int(np.sum(S['qp_rejected']))
    M['qp_hard_residual_failed_cycles'] = int(np.sum(S['qp_hard_residual_failed']))
    M['qp_torque_box_failed_cycles'] = int(np.sum(S['qp_torque_box_failed']))
    M['qp_timeout_cycles'] = int(np.sum(S['qp_timeout']))
    M['qp_deadline_exceeded_cycles'] = int(np.sum(S['qp_deadline_exceeded']))
    M['deadline_compliant'] = not bool(np.any(S['qp_deadline_exceeded']))
    M['qp_iteration_limit_cycles'] = int(np.sum(S['qp_iteration_limit']))
    M['envelope_checks_passed'] = (
        not bool(np.any(S['qp_rejected']))
        and bool(np.all(np.isfinite(S['delta_env'])
                        & (S['delta_env'] <= P['qp_residual_tol'])))
        and M['env_violation'] == 0
        and bool(np.all(np.isfinite(S['poststep_envelope_residual'])
                        & (S['poststep_envelope_residual'] <= P['qp_residual_tol']))))
    S['cycle_checks_passed'] = (
        (~S['qp_rejected'][:, 0]) & (~S['qp_timeout'][:, 0])
        & np.all(np.isfinite(S['delta_env']), axis=1)
        & (np.max(S['delta_env'], axis=1) <= P['qp_residual_tol'])
        & np.isfinite(S['poststep_envelope_residual'][:, 0])
        & (S['poststep_envelope_residual'][:, 0] <= P['qp_residual_tol'])
        & (~S['dist_box_violation'][:, 0])
        & (~S['poststep_dist_box_violation'][:, 0])).reshape(N, 1)
    if not P['use_qp']:
        S['cycle_checks_passed'][:] = False
    residual_failed = (~np.isfinite(S['poststep_envelope_residual'][:, 0])
                       | (S['poststep_envelope_residual'][:, 0] > P['qp_residual_tol']))
    M['poststep_residual_failed_cycles'] = int(np.sum(residual_failed))
    if P['use_qp']:
        M['poststep_failed_cycles'] = int(np.sum(S['qp_rejected'][:, 0] | residual_failed))
    else:
        M['poststep_failed_cycles'] = math.nan
        M['poststep_residual_failed_cycles'] = math.nan
        M['qp_rejected_cycles'] = math.nan
        M['current_cbf_failed_cycles'] = math.nan
        M['qp_hard_residual_failed_cycles'] = math.nan
        M['qp_torque_box_failed_cycles'] = math.nan
        M['qp_timeout_cycles'] = math.nan
        M['qp_deadline_exceeded_cycles'] = math.nan
        M['deadline_compliant'] = math.nan
    if P['use_qp']:
        bad_axis = ~np.isfinite(S['delta_env']) | (S['delta_env'] > P['qp_residual_tol'])
        M['current_cbf_failed_axis'] = np.sum(bad_axis, axis=0).astype(float)
        M['current_cbf_failed_cycles'] = int(np.sum(np.any(bad_axis, axis=1)))
    M['poststep_delta_s_max'] = float(np.max(S['poststep_delta_s']))
    M['dist_residual_max'] = float(np.max(S['dist_residual']))
    M['dist_box_margin'] = float(np.min(P['Dbar_body'][None, :]
                                        - np.abs(S['dist_residual_body'])))
    M['dist_box_violation_cycles'] = int(np.sum(S['dist_box_violation']))
    M['poststep_dist_box_violation_cycles'] = int(np.sum(S['poststep_dist_box_violation']))
    M['envelope_checks_passed'] = (M['envelope_checks_passed']
                                   and not bool(np.any(S['dist_box_violation']))
                                   and not bool(np.any(S['poststep_dist_box_violation'])))
    # Numerical flag only; NOT a full-domain or inter-sample certificate.
    M['envelope_certified'] = False
    M['certificate_scope'] = ('Sampled torque/current/next-state/residual-box checks '
                              'only; no full-domain or inter-sample certificate.')
    M['envelope_exit'] = S['envelope_exit']
    M['empirical_success'] = (not S['envelope_exit'] and M['env_violation'] == 0
                              and math.isfinite(M['T_morph'])
                              and math.isfinite(M['T_settled']))
    M['min_envelope_clearance'] = float(np.min(S['lam'] - np.abs(err * DTR)))
    M['critic_excitation_min'] = float(np.nanmin(S['critic_excitation_trace'])) \
        if np.any(np.isfinite(S['critic_excitation_trace'])) else math.nan
    M['replay_mismatch_max'] = float(np.max(S['replay_mismatch']))
    S['critic_excitation_min'] = M['critic_excitation_min']
    M['critic_admitted_samples'] = int(np.sum(S['replay_admitted']))
    theta_start = np.concatenate([[0.0], S['theta'][:-1, 0]])
    im = (S['t_start'][:, 0] >= P['t_start']) & (theta_start < P['theta_f'] - 1e-8)
    saturation_active = np.any(np.abs(S['u_app']) >= 0.999 * P['u_max'], axis=1)
    M['sat_morph_overlap'] = float(np.sum(saturation_active & im) * P['step'])
    M['sat_morph_moving_overlap'] = float(np.sum(
        saturation_active & im & (S['v'][:, 0] > 0)) * P['step'])
    M['sat_morph_paused_overlap'] = float(np.sum(
        saturation_active & im & (S['v'][:, 0] == 0)) * P['step'])
    iss = S['t'][:, 0] > 5
    M['rmse_ss'] = np.sqrt(np.mean(err[iss, :] ** 2, axis=0))
    ib = (S['t'][:, 0] >= 12) & (S['t'][:, 0] <= 15)
    M['burst_peak'] = float(np.max(np.abs(err[ib, :])))
    M['burst_iae'] = np.mean(np.abs(err[ib, :]), axis=0) * 3.0
    S['metrics'] = M
    return S