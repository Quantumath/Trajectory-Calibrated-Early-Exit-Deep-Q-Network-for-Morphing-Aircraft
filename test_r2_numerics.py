"""Independent deterministic regression tests (port of test_r2_numerics.m).

No closed-loop success is inferred from these unit tests. Random stream:
NumPy PCG64 seed 20261202 (documented difference from MATLAB rng).
"""
import math
import os

import numpy as np

from dec_params import dec_params, copy_params
from cbf_qp_filter import cbf_qp_filter, effectiveness_bounds
from cbf_residual_eval import cbf_residual_eval
from qp_last_iterate_accept import qp_last_iterate_accept
from ptfdo_step import ptfdo_step, new_observer
from model_dynamic_dec import model_dynamic_dec
from run_decision_sim import (run_decision_sim, attitude_jacobian,
                              attitude_jacobian_dot, plant_drift,
                              actuator_rate_map, braking_command)
from evidence_io import (RESULT_DIR, TRACE_DIR, ensure_dirs, save_result,
                         load_result, load_manifest, read_trace_csv)


def _random_rotation(rng):
    A = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _numerical_Rdot(x):
    h = 1e-6

    def f(z):
        return attitude_jacobian(z[0], z[1], z[2]) @ z[3:6]

    xd = np.array([
        x[3] + math.tan(x[1]) * (math.cos(x[0]) * x[5] + math.sin(x[0]) * x[4]),
        math.cos(x[0]) * x[4] - math.sin(x[0]) * x[5],
        (math.sin(x[0]) * x[4] + math.cos(x[0]) * x[5]) / math.cos(x[1]),
        0.0, 0.0, 0.0])
    return (f(x + h * xd) - f(x - h * xd)) / (2 * h)


def _actuator_reference_brake(previous, P):
    if P['tau_m'] > 0:
        command = previous - P['v_rate_max'] * P['tau_m']
        lag = previous + P['step'] * (command - previous) / P['tau_m']
    else:
        command = 0.0
        lag = command
    return max(0.0, min(previous + P['v_rate_max'] * P['step'],
                        max(previous - P['v_rate_max'] * P['step'], lag)))


def _check_trace_export(matfile, csvfile, required_names):
    L = load_result(matfile)
    S = L['S'] if 'S' in L else L['Se']
    names, T = read_trace_csv(csvfile)
    n = S['n_completed']
    ok = (len(next(iter(T.values()))) == n and len(names) == 58
          and set(required_names) <= set(names)
          and len(set(names)) == len(names))
    if ok and n:
        ok = bool(np.max(np.abs(T['t_end'] - T['t_start'] - S['parameters']['step'])) < 1e-12)
    ok = ok and (not S['envelope_exit'] or not S['metrics']['envelope_checks_passed'])
    return ok


def test_r2_numerics():
    ensure_dirs()
    # The fault-injection MC below loads the campaign manifest, exactly as
    # run_montecarlo.m does; MATLAB relied on a manifest left by a previous
    # campaign. On a fresh tree, establish one before any MC call.
    from evidence_io import build_manifest, save_manifest, TRACE_DIR
    if not os.path.isfile(os.path.join(TRACE_DIR, 'campaign_manifest.npz')):
        save_manifest(build_manifest(['regression']))
    P = dec_params()
    rng = np.random.Generator(np.random.PCG64(20261202))
    V = np.array([[(q >> 2) & 1, (q >> 1) & 1, q & 1] for q in range(8)], dtype=float)
    worst_grid = 0.0
    worst_vertex = 0.0
    bad_qp = 0
    bad_status = 0
    max_qp_time = 0.0
    max_iterations = 0
    first_qp_time = math.nan
    import time as _time
    emin, emax = effectiveness_bounds(P)
    for q in range(400):
        u_nom = (2 * rng.random(3) - 1) * 400
        s = (2 * rng.random(3) - 1) * 30
        R = _random_rotation(rng)
        B = R @ np.diag(1.0 / np.array([P['Ix'], P['Iy'], P['Iz']]))
        x1 = (2 * rng.random(3) - 1) * P['lam0']
        Cenv = {'B': B, 'A': 2 * np.diag(x1) @ B, 'b': -(1 + 20 * rng.random(3))}
        drift = -1e5 - abs(1000 * rng.standard_normal())
        t0 = _time.perf_counter()
        u, ds, _, de, st, it = cbf_qp_filter(u_nom, s, drift, P, Cenv)
        elapsed = _time.perf_counter() - t0
        if q == 0:
            first_qp_time = elapsed
        else:
            max_qp_time = max(max_qp_time, elapsed)
        max_iterations = max(max_iterations, it)
        for _ in range(101):
            ev = emin + (emax - emin) * rng.random(3)
            grid = max(drift + float(s @ u) + float(s @ (ev * u)), 0.0)
            worst_grid = max(worst_grid, abs(grid - ds))
            cu = Cenv['A'] * u[None, :]
            envv = np.maximum(Cenv['b'] + np.sum(cu * (1 + ev)[None, :], axis=1), 0.0)
            worst_grid = max(worst_grid, float(np.max(np.abs(envv - de))))
        for k in range(8):
            ev = emin + (emax - emin) * V[k, :]
            vertex = max(drift + float(s @ u) + float(s @ (ev * u)), 0.0)
            envv = np.maximum(Cenv['b'] + (Cenv['A'] * (1 + ev)[None, :]) @ u, 0.0)
            worst_vertex = max(worst_vertex, abs(vertex - ds))
            worst_vertex = max(worst_vertex, float(np.max(np.abs(envv - de))))
        bad_qp += int(np.any(de > P['qp_residual_tol']))
        bad_status += int(st <= 0)

    kin_err = 0.0
    ppc_err = 0.0
    hdot_err = 0.0
    for _ in range(200):
        xi = (2 * rng.random(3) - 1) * 0.8
        lm = 0.005 + rng.random(3) * 0.1
        dl = -(2 * rng.random(3) - 1) * 0.02
        x2 = (2 * rng.random(3) - 1) * 0.1
        x1 = xi * lm
        assert np.all(np.abs(x1) < lm)
        h = 1e-6
        lambda2 = -(2 * rng.random(3) - 1) * 0.02
        zz = np.concatenate([x1, lm, lambda2])
        dz = np.concatenate([x2, dl, lambda2])

        def hfun(z):
            return z[3:6] ** 2 - z[0:3] ** 2

        hnum = (hfun(zz + h * dz) - hfun(zz - h * dz)) / (2 * h)
        hana = 2 * lm * dl - 2 * x1 * x2
        hdot_err = max(hdot_err, float(np.max(np.abs(hnum - hana))))
        zp = np.concatenate([x1, lm])
        zd = np.concatenate([x2, dl])
        analytic = (x2 - xi * dl) / (lm * (1 - xi ** 2))
        numeric = (np.arctanh((zp + h * zd)[0:3] / (zp + h * zd)[3:6])
                   - np.arctanh((zp - h * zd)[0:3] / (zp - h * zd)[3:6])) / (2 * h)
        ppc_err = max(ppc_err, float(np.max(np.abs(analytic - numeric))))
        x = (2 * rng.random(6) - 1) * 0.3
        w = x[3:6]
        Rd = attitude_jacobian_dot(x[0], x[1], x[2], w)
        kin_err = max(kin_err, float(np.linalg.norm(Rd @ w - _numerical_Rdot(x))))

    # Independently constructed infeasible hard-envelope instance.
    Ci = {'B': B, 'A': 2 * np.diag((2 * rng.random(3) - 1) * P['lam0']) @ B,
          'b': 1e4 * np.ones(3)}
    ui, _, _, dei, sti, iti = cbf_qp_filter(u_nom, s, -1e5, P, Ci)
    infeasible_detected = sti <= 0 or bool(np.any(dei > P['qp_residual_tol']))

    # Repeatability and shared-residual checks.
    u_nom = (2 * rng.random(3) - 1) * 400
    s = (2 * rng.random(3) - 1) * 30
    B = _random_rotation(rng) @ np.diag(1.0 / np.array([P['Ix'], P['Iy'], P['Iz']]))
    Cenv = {'B': B, 'A': 2 * np.diag((2 * rng.random(3) - 1) * P['lam0']) @ B,
            'b': -(1 + 20 * rng.random(3))}
    u1, ds1, _, de1, st1, it1 = cbf_qp_filter(u_nom, s, -1e5, P, Cenv)
    u2, ds2, _, de2, st2, it2 = cbf_qp_filter(u_nom, s, -1e5, P, Cenv)
    repeat_error = float(np.max(np.abs(np.concatenate([u1 - u2, [ds1 - ds2], de1 - de2]))))
    dsq, deq, _, _, _ = cbf_residual_eval(u2, u_nom, s, -1e5, Cenv, emin, emax)
    shared_residual_error = float(np.max(np.abs(np.concatenate([[dsq - ds2], deq - de2]))))

    # Hand calculation with a deliberately nonidentity B.
    Cs = s.copy()
    Cs[0] = max(abs(Cs[0]), 1.0) + 0.5
    s_t = Cs
    Ct = {'B': 2 * np.eye(3), 'A': np.eye(3), 'b': -np.ones(3)}
    e0 = np.zeros(3)
    e1 = 0.1 * np.ones(3)
    ut = np.array([1.0, -2.0, 0.5])
    _, _, _, _, dst = cbf_residual_eval(ut, np.zeros(3), s_t, 0.0, Ct, e0, e1)
    raw_lower = float(s_t @ ut)
    effectiveness_term = float(np.sum(np.maximum(e0 * s_t * ut, e1 * s_t * ut)))
    effectiveness_term_error = abs(dst - (raw_lower + effectiveness_term))

    # Observer freeze / Euler checks.
    O = new_observer(P)
    O['eta'] = 0.1 * np.ones((P['m_fuzzy'], 3))
    w = np.array([0.1, -0.1, 0.05])
    Fb = np.zeros(3)
    O = ptfdo_step(O, w, Fb, np.zeros(3), P, P['step'], P['Td'] - P['step'])
    df_pre = O['df'].copy()
    dc_pre = O['dc'].copy()
    w1 = np.array([0.2, 0.1, -0.15])
    Z_pre = O['Z'].copy()
    ez_current_expected = w1 - Z_pre
    O = ptfdo_step(O, w1, Fb, np.zeros(3), P, P['step'], P['Td'])
    freeze_error = float(np.max(np.abs(np.concatenate([
        O['df'] - df_pre,
        O['dc'] - dc_pre - P['step'] * P['gamma_di'] * ez_current_expected]))))
    euler_error = float(np.max(np.abs(
        O['dc'] - dc_pre - P['step'] * P['gamma_di'] * ez_current_expected)))

    # current / held / zero / post raw-residual identities.
    ss = np.ones(3)
    Ct = {'A': -np.eye(3), 'B': np.eye(3), 'b': -100 * np.ones(3)}
    un = np.array([4.0, -3.0, 2.0])
    uc = np.array([1.0, 2.0, 3.0])
    uh = np.array([-1.0, 2.0, -3.0])
    _, _, _, _, raw_current = cbf_residual_eval(uc, un, ss, 5.0, Ct, emin, emax)
    _, _, _, _, raw_held = cbf_residual_eval(uh, un, ss, 5.0, Ct, emin, emax)
    _, _, _, _, raw_zero = cbf_residual_eval(np.zeros(3), un, ss, 5.0, Ct, emin, emax)
    _, _, _, _, raw_post = cbf_residual_eval(uc, un, ss, -100.0, Ct, emin, emax)
    expected_raw = [5 + uc.sum() + np.sum(np.maximum(emin * uc, emax * uc)),
                    5 + uh.sum() + np.sum(np.maximum(emin * uh, emax * uh)),
                    5.0,
                    -100 + uc.sum() + np.sum(np.maximum(emin * uc, emax * uc))]
    raw_residual_error = float(np.max(np.abs(
        np.array([raw_current, raw_held, raw_zero, raw_post]) - expected_raw)))

    # Plant residual decomposition.
    model_err = 0.0
    plant_decomp_err = 0.0
    Dmax = np.zeros(3)
    for _ in range(200):
        Pq = copy_params(P)
        Pq['inertia_scale'] = P['inertia_range'][0] + np.diff(P['inertia_range'])[0] * rng.random()
        Pq['theta'] = P['theta_f'] * rng.random()
        Pq['v'] = Pq['v_nom'] * rng.random()
        x = (2 * rng.random(6) - 1) * 0.3
        tq = 20 * rng.random()
        uq = (2 * rng.random(3) - 1) * P['u_max']
        Fd, Dd = plant_drift(tq, x, Pq)
        Dmax = np.maximum(Dmax, np.abs(Dd))
        Pq['u_applied'] = uq
        ft, _ = model_dynamic_dec(tq, x, Pq)
        Pq['u_applied'] = np.zeros(3)
        f0, _ = model_dynamic_dec(tq, x, Pq)
        E = (Pq['inertia_known'] / Pq['inertia_scale'] - 1) * np.eye(3)
        Bq = attitude_jacobian(x[0], x[1], x[2]) @ np.diag(
            1.0 / (np.array([P['Ix'], P['Iy'], P['Iz']]) * P['inertia_known']))
        Fdrift = attitude_jacobian_dot(x[0], x[1], x[2], x[3:6]) @ x[3:6]
        pred = Fd + Bq @ (np.eye(3) + E) @ uq + attitude_jacobian(x[0], x[1], x[2]) @ Dd
        actual = attitude_jacobian(x[0], x[1], x[2]) @ ft[3:6] + Fdrift
        plant_decomp_err = max(plant_decomp_err, float(np.max(np.abs(pred - actual))))
        model_err = max(model_err, float(np.max(np.abs(
            ft[3:6] - f0[3:6]
            - np.diag(1.0 / (np.array([P['Ix'], P['Iy'], P['Iz']]) * Pq['inertia_scale'])) @ uq))))

    try:
        from certcheck_r2 import certcheck_r2
        certcheck_r2({})
        certificate_input_rejected = False
    except Exception:
        certificate_input_rejected = True

    T = {
        'random_qp_cases': 400, 'worst_grid_residual': worst_grid,
        'worst_vertex_residual': worst_vertex, 'envelope_failures': bad_qp,
        'nonpositive_status': bad_status, 'max_iterations': max_iterations,
        'max_qp_time_ms': max_qp_time * 1000, 'qp_first_time_ms': first_qp_time * 1000,
        'kinematic_derivative_error': kin_err, 'ppc_derivative_error': ppc_err,
        'envelope_hdot_error': hdot_err, 'repeat_error': repeat_error,
        'shared_residual_error': shared_residual_error,
        'effectiveness_term_error': effectiveness_term_error,
        'freeze_error': freeze_error, 'euler_current_sample_error': euler_error,
        'raw_residual_error': raw_residual_error,
        'plant_decomposition_error': plant_decomp_err,
        'residual_zero_torque_error': model_err, 'residual_sample_max': Dmax,
        'certificate_input_rejected': certificate_input_rejected,
        'infeasible_detected': infeasible_detected,
    }
    for k, v in T.items():
        print('%s: %s' % (k, v))
    assert worst_grid < 1e-7, 'random-box residual mismatch'
    assert worst_vertex < 1e-7, 'vertex residual mismatch'
    assert bad_qp == 0 and bad_status == 0, 'QP feasibility regression failed'
    assert kin_err < 1e-5, 'kinematic derivative regression failed'
    assert ppc_err < 1e-5, 'PPC derivative regression failed'
    assert hdot_err < 1e-7, 'envelope hdot derivative regression failed'
    assert repeat_error == 0 and st1 == st2 and it1 == it2, 'QP repeatability failed'
    assert shared_residual_error < 1e-12, 'shared QP residual formula failed'
    assert effectiveness_term_error < 1e-12, "performance term must be s_eff'*E*u"
    assert freeze_error < 1e-12, 'observer freeze continuity failed'
    assert euler_error < 1e-12, 'observer Euler update must use current ez'
    assert raw_residual_error < 1e-12, 'current/held/zero/post residual identities failed'
    assert plant_decomp_err < 1e-10 and model_err < 1e-10, 'plant residual decomposition failed'
    assert certificate_input_rejected, 'certificate must not load an implicit MAT file'
    assert infeasible_detected, 'infeasible hard-envelope test was not detected'

    # Iteration cap + production acceptance with injected bad iterates.
    Pc = copy_params(P)
    Pc['qp_max_iter'] = 1
    Pc['emin'], Pc['emax'] = effectiveness_bounds(P)
    ucap, _, _, decap, stcap, itcap = cbf_qp_filter(u_nom, s, -1e5, Pc, Cenv)
    assert np.isscalar(itcap) and np.isscalar(stcap) and math.isfinite(stcap), \
        'Capped-solver output is incomplete; inspect the actual solver output.'
    assert np.all(np.abs(ucap) <= Pc['u_max']) and np.all(np.isfinite(decap)), \
        'Capped iterate has an invalid physical box or hard residual.'
    Ag = {'B': np.eye(3), 'A': np.zeros((3, 3)), 'b': np.zeros(3)}
    Pc['emin'] = np.zeros(3)
    Pc['emax'] = np.zeros(3)
    Aq = qp_last_iterate_accept(np.zeros(3), np.zeros(3), np.zeros(3), 0.0, Ag, Pc, False)
    assert Aq['accepted'] and Aq['hard_residual'] == 0, 'Zero-residual acceptance failed.'
    for residual_scale in (1, 2, math.inf, math.nan):
        Ag['b'] = residual_scale * Pc['qp_residual_tol'] * np.ones(3)
        Ag['A'] = np.zeros((3, 3))
        Aq = qp_last_iterate_accept(np.zeros(3), np.zeros(3), np.zeros(3), 0.0, Ag, Pc, False)
        if residual_scale == 1:
            assert Aq['accepted'], 'Tolerance-boundary acceptance changed.'
        else:
            assert Aq['rejected'] and Aq['bad_residual'], \
                'Excess/nonfinite hard residual was not rejected.'
    Ag['b'] = np.zeros(3)
    bad_u = np.zeros(3)
    bad_u[0] = Pc['u_max'] + 1e-6
    Aq = qp_last_iterate_accept(bad_u, np.zeros(3), np.zeros(3), 0.0, Ag, Pc, False)
    assert Aq['rejected'] and Aq['torque_box_failed'], 'Out-of-box torque was accepted.'
    Aq = qp_last_iterate_accept(np.zeros(3), np.zeros(3), np.zeros(3), 0.0, Ag, Pc, True)
    assert Aq['rejected'], 'A forced hold must reject the returned iterate.'
    for bad_torque in (math.inf, math.nan):
        bad_u = np.zeros(3)
        bad_u[0] = bad_torque
        Aq = qp_last_iterate_accept(bad_u, np.zeros(3), np.zeros(3), 0.0, Ag, Pc, False)
        assert Aq['rejected'] and Aq['torque_box_failed'] and Aq['bad_residual'], \
            'Nonfinite returned torque was not rejected by both checks.'

    # Forced production hold retains an explicitly rejected torque cycle.
    Ph = copy_params(P)
    Ph['force_overrun_cycles'] = 1
    Sh = run_decision_sim(Ph)
    kh = np.flatnonzero(Sh['qp_rejected'][:, 0])
    assert kh.size and kh[0] + 1 > 1 and Sh['qp_timeout'][kh[0], 0] \
        and np.array_equal(Sh['u_app'][kh[0], :], Sh['u_app'][kh[0] - 1, :]) \
        and not Sh['cycle_checks_passed'][kh[0], 0] \
        and not Sh['metrics']['envelope_checks_passed'], \
        'Production hold did not retain an explicitly rejected torque cycle.'
    T['production_gate_valid'] = True

    # Optional critic must not bypass terminal-angle/stopping safeguards.
    for use_qp in (True, False):
        Pc = copy_params(P)
        Pc['use_adp'] = True
        Pc['use_qp'] = use_qp
        Sc = run_decision_sim(Pc)
        assert Sc['metrics']['empirical_success'] and Sc['metrics']['actuator_settled'] \
            and np.max(Sc['theta']) <= Pc['theta_f'] + 1e-9 \
            and abs(Sc['theta'][-1, 0] - Pc['theta_f']) <= 1e-9 \
            and Sc['v_next'][-1, 0] == 0, \
            'Optional critic bypassed the ideal-actuator terminal landing.'
    T['optional_critic_terminal_valid'] = True

    # Scalar identity for maximal braking.
    actuator_unit_error = 0.0
    for tm in (0.0, 0.075, 0.3, 0.6):
        Pt = copy_params(P)
        Pt['tau_m'] = tm
        Pt['v_rate_max'] = 30.0
        for vv in (0.0, 0.03, 0.15, 3.0):
            expected = max(0.0, vv - Pt['v_rate_max'] * Pt['step'])
            actuator_unit_error = max(actuator_unit_error,
                                      abs(expected - _actuator_reference_brake(vv, Pt)))
    assert actuator_unit_error == 0, 'Discrete maximal-braking map mismatch.'

    # Finite-slew closed-loop regression.
    Pa = copy_params(P)
    Pa['T_end'] = 20.0
    Pa['tau_m'] = 0.075
    Pa['v_rate_max'] = 30.0
    Sa = run_decision_sim(Pa)
    dv = np.concatenate([[Sa['v'][0, 0]], Sa['v'][1:, 0] - Sa['v_next'][:-1, 0]])
    actuator_slew_error = max(0.0, float(np.max(np.abs(dv))) / P['step'] - Pa['v_rate_max'] - 1e-9)
    actuator_stopped = Sa['metrics']['actuator_settled']
    assert actuator_slew_error == 0, 'finite-slew actuator limit was violated'
    assert actuator_stopped, 'finite-slew actuator failed to settle over the full mission'
    assert abs(Sa['v'][0, 0]) <= 1e-12 \
        and np.all(np.abs(Sa['v'][1:, 0] - Sa['v_next'][:-1, 0]) <= 1e-10), \
        'The logged next-step rate does not match the following actuator sample.'
    assert np.max(Sa['theta']) <= Sa['parameters']['theta_f'] + 1e-9, \
        'finite-slew actuator overshot its physical target'
    assert Sa['metrics']['envelope_checks_passed'], \
        'finite-slew trajectory failed its numerical acceptance checks'
    for tm in (0.0, 0.075, 0.15, 0.3, 0.6):
        Pb = copy_params(P)
        Pb['tau_m'] = tm
        Pb['v_rate_max'] = 30.0
        Sb = run_decision_sim(Pb)
        dv = np.concatenate([[Sb['v'][0, 0]], Sb['v'][1:, 0] - Sb['v_next'][:-1, 0]])
        err = max(0.0, float(np.max(np.abs(dv))) / Pb['step'] - Pb['v_rate_max'] - 1e-9)
        assert np.max(Sb['theta']) <= Sb['parameters']['theta_f'] + 1e-9, \
            'An actuator-grid member overshot its physical target.'
        assert err == 0 and Sb['metrics']['actuator_settled'] \
            and Sb['metrics']['envelope_checks_passed'], \
            'An actuator-grid member failed slew, settling, or residual acceptance.'

    # Fault-injection record retention.
    from run_montecarlo import run_montecarlo
    Mf = run_montecarlo(1, 1)
    fault_record_valid = (not Mf['empirical_success'][0] and not Mf['checks_passed'][0]
                          and not Mf['certified'][0] and Mf['failure_reason'][0] != ''
                          and np.all(np.isnan(Mf['qp_rejected'])))
    assert fault_record_valid, 'fault-injection record is incomplete'

    # Deliberately severe disturbance actually crosses the PPC envelope.
    Pe = copy_params(P)
    Pe['bursts'] = np.array([[0.0, 20.0, 50.0, 50.0, 50.0]])
    Pe['u_max'] = 1.0
    Pe['use_observer'] = False
    Se = run_decision_sim(Pe)
    assert Se['envelope_exit'] and 0 < Se['n_completed'] < round(Pe['T_end'] / Pe['step']), \
        'The early-exit regression did not actually reach the envelope.'
    assert Se['t'].shape == (Se['n_completed'], 1) \
        and Se['x'].shape == (Se['n_completed'], 6) \
        and np.all(np.isnan(Se['failed_torque'])) \
        and not Se['metrics']['envelope_checks_passed'], \
        'The early-exit record contains unexecuted or fictitious samples.'
    manifest = load_manifest()
    Se['source_manifest'] = manifest
    save_result(os.path.join(RESULT_DIR, 'r2_early_exit'), Se=Se, Pe=Pe)

    # Ordinary and truncated exports use identical, unique physical columns.
    early_exit_error = 'not evaluated'
    try:
        from run_r2_campaign import run_r2_campaign
        from certcheck_r2 import certcheck_r2
        run_r2_campaign(['nominal', 'export'], True)
        certcheck_r2(Se, os.path.join(RESULT_DIR, 'r2_early_exit_certificate'))
        required_names = [
            't_start', 't_end', 'x_end_6', 'cmd_end_3', 'u_nom_start_3',
            'u_app_zoh_3', 'scheduler_v_cmd_start', 'v_cmd_start', 'v_zoh',
            'v_next_end', 'margin_start', 'dhat_start_3', 'Dtrue_3', 'ez_norm',
            'delta_s', 'delta_env_3', 'qp_status', 'qp_exit_status', 'rejected',
            'current_perf_raw', 'held_perf_raw', 'zero_torque_perf_raw',
            'cycle_checks_passed', 'poststep_envelope_residual',
            'dist_residual_body_3', 'poststep_dist_box_violation',
            'failure_reason', 'failed_time_s']
        nominal_export_valid = _check_trace_export(
            os.path.join(RESULT_DIR, 'r2_nominal'),
            os.path.join(TRACE_DIR, 'nominal_cycles.csv'), required_names)
        early_exit_record_valid = _check_trace_export(
            os.path.join(RESULT_DIR, 'r2_early_exit'),
            os.path.join(TRACE_DIR, 'early_exit_cycles.csv'), required_names)
        _, Te = read_trace_csv(os.path.join(TRACE_DIR, 'early_exit_cycles.csv'))
        early_exit_record_valid = early_exit_record_valid \
            and Te['failure_reason'][-1] != '' \
            and Te['failed_time_s'][-1] == Se['failed_time']
        assert nominal_export_valid, 'Nominal trace export/time semantics failed.'
        if not early_exit_record_valid:
            raise AssertionError('Truncated trace export/time semantics failed.')
    except Exception as exc:
        early_exit_record_valid = False
        nominal_export_valid = False
        early_exit_error = str(exc)
    assert early_exit_record_valid, \
        'Actual early-exit export regression failed: %s' % early_exit_error

    M = load_manifest()
    manifest_valid = (M['source_unchanged']
                      and len(M['source_hash']) == len(M['source_files'])
                      and all(len(h) == 64 for h in M['source_hash']))
    assert manifest_valid, 'source manifest is missing a complete digest'
    T['nominal_export_valid'] = nominal_export_valid
    T['actuator_slew_error'] = actuator_slew_error
    T['actuator_stopped'] = actuator_stopped
    T['fault_record_valid'] = fault_record_valid
    T['early_exit_record_valid'] = early_exit_record_valid
    T['manifest_valid'] = manifest_valid
    T['source_manifest'] = M
    T['regression_version'] = '2026-12-04-python'
    save_result(os.path.join(RESULT_DIR, 'r2_numerical_regression'), T=T)
    print('TEST_R2_NUMERICS_PASS')
    return T


if __name__ == '__main__':
    test_r2_numerics()