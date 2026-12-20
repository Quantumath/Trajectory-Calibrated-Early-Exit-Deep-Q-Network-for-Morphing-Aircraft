"""Revision experiment battery (port of run_revision_experiments.m).

Parts: baselines, gating/gating_member/gating_merge, timing,
sensitivity/sensitivity_merge, burstgap, morphmodel. Source hashes bind
every partial file to one campaign.
"""
import math
import os

import numpy as np

from dec_params import dec_params, copy_params
from run_decision_sim import run_decision_sim, prctile
from evidence_io import (RESULT_DIR, ensure_dirs, save_result, load_result,
                         load_manifest, current_hashes, recheck_sources,
                         nan_safe_equal)


def _res(name):
    return os.path.join(RESULT_DIR, name)


def _failed_baseline(S):
    return {
        'failed': True, 'failure_time': S['failed_time'],
        'reason': S['failure_reason'], 'rmse_ss': np.full(3, math.nan),
        'burst_peak': math.nan, 'burst_iae': np.full(3, math.nan),
        'T_morph': math.nan, 'T_settled': math.nan, 'env_viol': math.nan,
        'sat_morph': math.nan, 'sat_dwell': math.nan, 'delta_max': math.nan,
        'certified': False, 'checks_passed': False, 'postfail': math.nan,
        'empirical_success': False, 'qp_rejected': math.nan,
        'nonpositive_exit': math.nan, 'host_deadline_exceeded': math.nan,
        'dist_box_failed': math.nan, 'poststep_dist_box_failed': math.nan,
    }


def _ok_baseline(S, P):
    m = S['metrics']
    return {
        'failed': False, 'rmse_ss': m['rmse_ss'], 'burst_peak': m['burst_peak'],
        'burst_iae': m['burst_iae'], 'T_morph': m['T_morph'],
        'T_settled': m['T_settled'], 'env_viol': m['env_violation'],
        'sat_morph': m['sat_morph_overlap'], 'sat_dwell': m['sat_dwell'],
        'delta_max': m['delta_max'], 'certified': m['envelope_certified'],
        'checks_passed': bool(P['use_qp'] and m['envelope_checks_passed']),
        'postfail': m['poststep_failed_cycles'],
        'empirical_success': m['empirical_success'],
        'qp_rejected': m['qp_rejected_cycles'],
        'nonpositive_exit': m['qp_nonpositive_exit_cycles'],
        'host_deadline_exceeded': m['qp_deadline_exceeded_cycles'],
        'dist_box_failed': m['dist_box_violation_cycles'],
        'poststep_dist_box_failed': m['poststep_dist_box_violation_cycles'],
    }


BASELINE_CASES = [
    # name, sched, qp, gate, obs, adp, sched_mode, aw
    ('B1_fixedSMC', False, False, False, False, False, 'margin', False),
    ('B2_obsSMC', False, False, False, True, False, 'margin', False),
    ('B3_composite', False, False, False, True, False, 'margin', False),
    ('B4_QPnoSched', False, True, False, True, False, 'margin', False),
    ('B5_AW', False, False, False, True, False, 'margin', True),
    ('B6_RG', True, True, True, True, False, 'rg', False),
    ('A1_noSched', False, True, True, True, False, 'margin', False),
    ('A2_noGate', True, True, False, True, False, 'margin', False),
    ('A3_noObs', True, True, True, False, False, 'margin', False),
    ('P0_proposed', True, True, True, True, False, 'margin', False),
]

GATING_CFG = [
    # name, adp, qp, gating, g_min
    ('G0_noADP', False, True, True, 0.05),
    ('G1_ADPnoQP', True, False, False, 0.05),
    ('G2_QPnoGate', True, True, False, 0.05),
    ('G3_softGate', True, True, True, 0.05),
    ('G4_hardFreeze', True, True, True, 0.0),
]

SENSITIVITY_SWEEPS = [
    ('u_max', lambda: np.linspace(160, 200, 9)),
    ('d1', lambda P0: P0['d1'] * np.linspace(0.5, 2.0, 9)),
    ('burst_dur', lambda: np.linspace(0.5, 2.0, 9)),
    ('burst_t0', lambda: np.linspace(11.5, 13.5, 9)),
    ('obs_bias', lambda: np.linspace(0.5, 1.0, 9)),
    ('tau_m', lambda: np.linspace(0, 0.6, 9)),
]


def run_revision_experiments(parts, sweep_name=''):
    if isinstance(parts, str):
        parts = [parts]
    if not parts:
        parts = ['all']
    valid = {'all', 'baselines', 'gating', 'gating_member', 'gating_merge',
             'timing', 'sensitivity', 'sensitivity_merge', 'burstgap', 'morphmodel'}
    if not set(parts) <= valid:
        raise AssertionError('Unknown revision experiment part.')

    def run_part(name):
        return 'all' in parts or name in parts

    ensure_dirs()
    print('REVISION_ENTER %s' % ','.join(parts))
    P0 = dec_params()
    source_manifest = load_manifest()
    if current_hashes(source_manifest) != source_manifest['source_hash']:
        raise AssertionError('A partial experiment does not match the campaign source hashes.')

    # ============ C6: extended baselines, nominal + stress ============
    if run_part('baselines'):
        Ps = copy_params(P0)
        Ps['bursts'][3, 2:5] = [1.0, 0.85, 0.70]
        Ps['u_max'] = 185.0
        R = {}
        for (name, sched, qp, gate, obs, adp, mode, aw) in BASELINE_CASES:
            for scen in (1, 2):
                P = copy_params(P0 if scen == 1 else Ps)
                tag = 'nom' if scen == 1 else 'stress'
                P['use_scheduler'] = sched
                P['use_qp'] = qp
                P['use_gating'] = gate
                P['use_observer'] = obs
                P['use_adp'] = adp
                P['sched_mode'] = mode
                P['use_aw'] = aw
                print('BASELINE_BEGIN %s %s' % (tag, name))
                S = run_decision_sim(P)
                S['source_manifest'] = source_manifest
                save_result(_res('r2_%s_%s' % (tag, name)), S=S, P=P)
                print('BASELINE_SAVED %s %s' % (tag, name))
                R.setdefault(tag, {})[name] = (
                    _failed_baseline(S) if S['envelope_exit'] else _ok_baseline(S, P))
        R['source_manifest'] = source_manifest
        save_result(_res('r2_summary'), R=R, source_manifest=source_manifest)

    # ============ C5: gating ablation (5 variants) ============
    if run_part('gating') or run_part('gating_member') or run_part('gating_merge'):
        if run_part('gating') or run_part('gating_member'):
            if run_part('gating_member') and sweep_name not in [g[0] for g in GATING_CFG]:
                raise AssertionError('Unknown independent gating member: %s' % sweep_name)
            G = {}
            for (name, adp, qp, gating, gmin) in GATING_CFG:
                if run_part('gating_member') and name != sweep_name:
                    continue
                P = copy_params(P0)
                P['use_adp'] = adp
                P['use_qp'] = qp
                P['use_gating'] = gating
                P['g_min'] = gmin
                print('GATING_BEGIN %s' % name)
                S = run_decision_sim(P)
                S['source_manifest'] = source_manifest
                save_result(_res('r2_gate_%s' % name), S=S, P=P)
                if S['envelope_exit']:
                    member = {
                        'failed': True, 'failure_time': S['failed_time'],
                        'reason': S['failure_reason'],
                        'rmse_ss': np.full(3, math.nan), 'burst_peak': math.nan,
                        'T_morph': math.nan, 'env_viol': math.nan,
                        'Wnorm_end': math.nan,
                        'Wnorm_max': float(np.max(S['Wnorm'])),
                        'dB_rms': float(np.sqrt(np.nanmean(S['delta_B'] ** 2))),
                        'dB_max': float(np.nanmax(np.abs(S['delta_B']))),
                        'dB_exec_rms': float(np.sqrt(np.nanmean(S['delta_B_exec'][1:] ** 2))),
                        'excitation_min': float(np.nanmin(S['critic_excitation_trace'])),
                        'dev_mean': float(np.mean(S['dev'])),
                        'gate_off': float(np.mean(S['gate'][:, 0] < 1)),
                    }
                else:
                    member = {
                        'failed': False, 'rmse_ss': S['metrics']['rmse_ss'],
                        'burst_peak': S['metrics']['burst_peak'],
                        'T_morph': S['metrics']['T_morph'],
                        'env_viol': S['metrics']['env_violation'],
                        'Wnorm_end': float(S['Wnorm'][-1, 0]),
                        'Wnorm_max': float(np.max(S['Wnorm'])),
                        'dB_rms': float(np.sqrt(np.mean(S['delta_B'] ** 2))),
                        'dB_max': float(np.max(np.abs(S['delta_B']))),
                        'dB_exec_rms': float(np.sqrt(np.mean(S['delta_B_exec'][1:] ** 2))),
                        'excitation_min': S['metrics']['critic_excitation_min'],
                        'dev_mean': float(np.mean(S['dev'])),
                        'gate_off': S['metrics']['gate_off_frac'],
                    }
                if not run_part('gating_member'):
                    G[name] = member
                else:
                    Gm = {name: member}
                    save_result(_res('r2_gate_member_%s' % name),
                                G=Gm, source_manifest=source_manifest)
                    print('GATING_MEMBER_COMPLETE %s' % name)
            if not run_part('gating_member'):
                G['source_manifest'] = source_manifest
                save_result(_res('r2_gate_summary'), G=G, source_manifest=source_manifest)
        if run_part('gating_merge'):
            G = {}
            for (name, *_rest) in GATING_CFG:
                L = load_result(_res('r2_gate_member_%s' % name))
                if list(L['G'].keys()) != [name] or \
                        L['source_manifest']['source_hash'] != source_manifest['source_hash']:
                    raise AssertionError('Gating member is incomplete or stale: %s.' % name)
                G[name] = L['G'][name]
            G['source_manifest'] = source_manifest
            save_result(_res('r2_gate_summary'), G=G, source_manifest=source_manifest)
            print('GATING_MERGE_COMPLETE')

    # ============ C10: QP timing ============
    if run_part('timing'):
        L = load_result(_res('r2_nom_P0_proposed'))
        if L['S']['source_manifest']['source_hash'] != source_manifest['source_hash']:
            raise AssertionError('Timing input has stale hashes.')
        qt = L['S']['qp_time'][:, 0] * 1000.0
        T = {
            'mean': float(np.mean(qt)), 'max': float(np.max(qt)),
            'p99': prctile(qt, 99), 'p95': prctile(qt, 95), 'n': int(qt.size),
            'host_overrun_cycles': int(np.sum(L['S']['qp_deadline_exceeded'])),
            'rejected_cycles': L['S']['metrics']['qp_rejected_cycles'],
            'nonpositive_exit_cycles': L['S']['metrics']['qp_nonpositive_exit_cycles'],
            'scope': ('Desktop host solve time only; deterministic offline runs apply '
                      'accepted iterates regardless of host overruns.'),
            'source_manifest': source_manifest,
        }
        save_result(_res('r2_timing'), T=T, source_manifest=source_manifest)

    # ============ C7: sensitivity sweeps ============
    if run_part('sensitivity'):
        sweep_names = [s[0] for s in SENSITIVITY_SWEEPS]
        if sweep_name and sweep_name not in sweep_names:
            raise AssertionError('Unknown sensitivity sweep: %s' % sweep_name)
        Sv = {}
        for (nm, vals_fn) in SENSITIVITY_SWEEPS:
            if sweep_name and nm != sweep_name:
                continue
            vals = vals_fn(P0) if nm == 'd1' else vals_fn()
            n = len(vals)
            rm = np.full((n, 3), math.nan)
            tm = np.full(n, math.nan); ts = np.full(n, math.nan)
            ev = np.full(n, math.nan); bp = np.full(n, math.nan)
            checks = np.zeros(n, bool); success = np.zeros(n, bool)
            settled = np.zeros(n, bool); slew = np.full(n, math.nan)
            for j in range(n):
                P = copy_params(P0)
                if nm == 'u_max':
                    P['u_max'] = float(vals[j])
                elif nm == 'd1':
                    P['d1'] = float(vals[j])
                elif nm == 'burst_dur':
                    P['bursts'][3, 1] = P['bursts'][3, 0] + vals[j]
                elif nm == 'burst_t0':
                    P['bursts'][3, 0] = vals[j]
                    P['bursts'][3, 1] = vals[j] + 1.0
                elif nm == 'obs_bias':
                    P['S0x_est_scale'] = float(vals[j])
                elif nm == 'tau_m':
                    P['tau_m'] = float(vals[j])
                    P['v_rate_max'] = 30.0
                print('SENSITIVITY_BEGIN %s %d' % (nm, j + 1))
                S = run_decision_sim(P)
                S['source_manifest'] = source_manifest
                save_result(_res('r2_sensitivity_%s_%02d' % (nm, j + 1)), S=S, P=P)
                print('SENSITIVITY_SAVED %s %d' % (nm, j + 1))
                m = S['metrics']
                rm[j, :] = m['rmse_ss']; tm[j] = m['T_morph']; ts[j] = m['T_settled']
                settled[j] = m['actuator_settled']
                ev[j] = m['env_violation']; bp[j] = m['burst_peak']
                checks[j] = m['envelope_checks_passed']
                success[j] = m['empirical_success']
                if math.isfinite(P['v_rate_max']):
                    # MATLAB: [S.v(1); S.v(2:end)-S.v_next(1:end-1)]
                    dv = np.concatenate([[S['v'][0, 0]],
                                         S['v'][1:, 0] - S['v_next'][:-1, 0]])
                    slew[j] = max(0.0, float(np.max(np.abs(dv))) / P['step']
                                  - P['v_rate_max'] - 1e-9)
            Sv[nm] = {
                'vals': np.asarray(vals, dtype=float), 'rmse': rm,
                'T_morph': tm, 'T_settled': ts, 'env': ev, 'burst_peak': bp,
                'checks_passed': checks, 'empirical_success': success,
                'actuator_settled': settled, 'slew_error': slew,
            }
            save_result(_res('r2_sensitivity'), Sv=Sv, source_manifest=source_manifest)
            save_result(_res('r2_sensitivity_%s' % nm),
                        Sv_member={nm: Sv[nm]}, source_manifest=source_manifest)
            print('SENSITIVITY_COMPLETE %s' % nm)
    if run_part('sensitivity_merge'):
        names = ['u_max', 'd1', 'burst_dur', 'burst_t0', 'obs_bias', 'tau_m']
        Sv = {}
        for nm in names:
            L = load_result(_res('r2_sensitivity_%s' % nm))
            if L['source_manifest']['source_hash'] != source_manifest['source_hash']:
                raise AssertionError('Sensitivity members have inconsistent source hashes.')
            Sv[nm] = L['Sv_member'][nm]
        Sv['source_manifest'] = source_manifest
        save_result(_res('r2_sensitivity'), Sv=Sv, source_manifest=source_manifest)
        print('SENSITIVITY_MERGE_COMPLETE')

    # ============ C7: burst-count / gap stress ============
    if run_part('burstgap'):
        B = {}
        gaps = [1.0, 0.5, 0.2, 0.05]
        for j, g in enumerate(gaps, start=1):
            P = copy_params(P0)
            t0 = 12.5
            P['bursts'] = np.vstack([
                P0['bursts'][0:3, :],
                [t0, t0 + 0.5, 0.9, 0.75, 0.6],
                [t0 + 0.5 + g, t0 + 1.0 + g, 0.9, 0.75, 0.6],
                [t0 + 1.0 + 2 * g, t0 + 1.5 + 2 * g, 0.9, 0.75, 0.6],
            ])
            S = run_decision_sim(P)
            S['source_manifest'] = source_manifest
            save_result(_res('r2_burstgap_%d' % j), S=S, P=P)
            m = S['metrics']
            B['gap%d' % j] = {
                'gap': g, 'T_morph': m['T_morph'], 'T_settled': m['T_settled'],
                'env': m['env_violation'], 'rmse_ss': m['rmse_ss'],
                'checks_passed': m['envelope_checks_passed'],
                'empirical_success': m['empirical_success'],
            }
        B['source_manifest'] = source_manifest
        save_result(_res('r2_burstgap'), B=B, source_manifest=source_manifest)

    # ============ C8: morphing-disturbance sensitivity ============
    if run_part('morphmodel'):
        M = {'scope': ('Exogenous rate-disturbance sensitivity only; no stateful '
                       'hysteresis or independent nonlinear structural dynamics.')}
        for mod in ('linear', 'saturating', 'hysteretic'):
            P = copy_params(P0)
            P['morph_model'] = mod
            if mod == 'hysteretic':
                P['hyst_sign'] = 1.0
            P['tau_m'] = 0.2
            P['v_rate_max'] = 30.0
            S = run_decision_sim(P)
            S['source_manifest'] = source_manifest
            save_result(_res('r2_morphmodel_%s' % mod), S=S, P=P)
            m = S['metrics']
            dv = np.concatenate([[S['v'][0, 0]],
                                 S['v'][1:, 0] - S['v_next'][:-1, 0]])
            M[mod] = {
                'rmse_ss': m['rmse_ss'], 'T_morph': m['T_morph'],
                'T_settled': m['T_settled'], 'env': m['env_violation'],
                'burst_peak': m['burst_peak'],
                'empirical_success': m['empirical_success'],
                'checks_passed': m['envelope_checks_passed'],
                'slew_error': max(0.0, float(np.max(np.abs(dv))) / P['step']
                                  - P['v_rate_max'] - 1e-9),
            }
        # correlated worst corner
        P = copy_params(P0)
        P['inertia_scale'] = 1.3
        P['u_max'] = 170.0
        P['bursts'][3, 2:5] = [1.0, 0.85, 0.7]
        P['S0x_base'] = P0['S0x_base'] * 1.3
        P['d1'] = P0['d1'] * 1.3
        S = run_decision_sim(P)
        S['source_manifest'] = source_manifest
        save_result(_res('r2_morphmodel_worst_corner'), S=S, P=P)
        m = S['metrics']
        M['worst_corner'] = {
            'rmse_ss': m['rmse_ss'], 'T_morph': m['T_morph'],
            'T_settled': m['T_settled'], 'env': m['env_violation'],
            'burst_peak': m['burst_peak'],
            'checks_passed': m['envelope_checks_passed'],
            'empirical_success': m['empirical_success'],
            'envelope_exit': S['envelope_exit'],
            'failed_time': S['failed_time'] if S['envelope_exit'] else math.nan,
            'failure_reason': S['failure_reason'] if S['envelope_exit'] else '',
        }
        M['source_manifest'] = source_manifest
        save_result(_res('r2_morphmodel'), M=M, source_manifest=source_manifest)

    recheck_sources(source_manifest, 'a partial experiment')
    print('revision experiment requested part(s) done')