"""Independent same-source campaign audit (port of export_campaign_evidence.m).

Validates and exports scalar evidence from a completed campaign bound to
one frozen source manifest. Recomputes reported trajectory scalars from
raw samples; cross-checks every CSV against its .npz source. This routine
does NOT convert sampled checks into a safety certificate.
"""
import math
import os

import numpy as np

from evidence_io import (ROOT_DIR, RESULT_DIR, TRACE_DIR, ensure_dirs,
                         save_result, load_result, load_manifest,
                         current_hashes, assert_manifest_entry,
                         read_trace_csv, write_trace_csv,
                         csv_numeric_equal, text_equal, nan_safe_equal,
                         SOURCE_FILES)
from run_decision_sim import prctile
from scheduler_table_export import scheduler_table_export

RTD = 180.0 / math.pi

BASELINE_NAMES = ['B1_fixedSMC', 'B2_obsSMC', 'B3_composite', 'B4_QPnoSched',
                  'B5_AW', 'B6_RG', 'A1_noSched', 'A2_noGate', 'A3_noObs',
                  'P0_proposed']
GATE_NAMES = ['G0_noADP', 'G1_ADPnoQP', 'G2_QPnoGate', 'G3_softGate',
              'G4_hardFreeze']
SENS_NAMES = ['u_max', 'd1', 'burst_dur', 'burst_t0', 'obs_bias', 'tau_m']

# (CSV logical field, raw S field): identical map to run_r2_campaign export.
TRACE_FIELD_MAP = [
    ('t_start', 't_start'), ('t_end', 't'), ('x_end', 'x'), ('cmd_end', 'cmd'),
    ('u_nom_start', 'u_nom'), ('u_app_zoh', 'u_app'),
    ('scheduler_v_cmd_start', 'scheduler_v_cmd'), ('v_cmd_start', 'v_cmd'),
    ('v_zoh', 'v'), ('v_next_end', 'v_next'), ('margin_start', 'margin'),
    ('dhat_start', 'dhat'), ('Dtrue', 'Dtrue'), ('ez_norm', 'ez_norm'),
    ('delta_s', 'delta_qp'), ('delta_env', 'delta_env'), ('qp_status', 'qp_status'),
    ('qp_time_s', 'qp_time'), ('deviation_Nm', 'dev'), ('gate', 'gate'),
    ('critic_norm', 'Wnorm'), ('bellman_residual', 'delta_B'),
    ('bellman_residual_executed_policy', 'delta_B_exec'),
    ('qp_exit_status', 'qp_exit_status'), ('timeout', 'qp_timeout'),
    ('rejected', 'qp_rejected'), ('current_perf_raw', 'qp_current_perf_raw'),
    ('held_perf_raw', 'qp_held_perf_raw'),
    ('zero_torque_perf_raw', 'qp_zero_torque_perf_raw'),
    ('cycle_checks_passed', 'cycle_checks_passed'),
    ('poststep_residual', 'poststep_residual'),
    ('poststep_envelope_residual', 'poststep_envelope_residual'),
    ('poststep_delta_s', 'poststep_delta_s'), ('dist_residual', 'dist_residual'),
    ('dist_residual_body', 'dist_residual_body'),
    ('current_dist_box_violation', 'dist_box_violation'),
    ('poststep_dist_box_violation', 'poststep_dist_box_violation'),
]


def _res(name):
    return os.path.join(RESULT_DIR, name)


def _tr(name):
    return os.path.join(TRACE_DIR, name)


def _ascol(v):
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = a.reshape(1)
    return a


def _concat_cols(vals):
    cols = [_ascol(v).reshape(-1, 1) for v in vals]
    return np.hstack(cols)


def _table_schema(names, n):
    return {'rows': int(n), 'columns': len(names), 'names': list(names)}


def gate_struct_equal(A, B):
    """NaN-safe struct comparison for critic gate summaries."""
    if set(A.keys()) != set(B.keys()):
        return False
    for k in A:
        a, b = A[k], B[k]
        if isinstance(a, str) or isinstance(b, str):
            if a != b:
                return False
        elif isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
            if bool(a) != bool(b):
                return False
        else:
            if not csv_numeric_equal(_ascol(a), _ascol(b)):
                return False
    return True


def assert_principal_summary(q, S, label):
    if q['failed'] != S['envelope_exit']:
        raise AssertionError('%s failure status differs from raw data.' % label)
    if q['failed']:
        return
    m = S['metrics']
    ok = (csv_numeric_equal(q['rmse_ss'], m['rmse_ss'])
          and csv_numeric_equal(q['burst_peak'], m['burst_peak'])
          and csv_numeric_equal(q['burst_iae'], m['burst_iae'])
          and csv_numeric_equal(q['T_morph'], m['T_morph'])
          and csv_numeric_equal(q['T_settled'], m['T_settled'])
          and csv_numeric_equal(q['env_viol'], m['env_violation'])
          and csv_numeric_equal(q['sat_morph'], m['sat_morph_overlap'])
          and csv_numeric_equal(q['sat_dwell'], m['sat_dwell'])
          and csv_numeric_equal(q['delta_max'], m['delta_max'])
          and q['checks_passed'] == bool(S['parameters']['use_qp']
                                         and m['envelope_checks_passed'])
          and q['empirical_success'] == m['empirical_success']
          and q['certified'] == m['envelope_certified']
          and csv_numeric_equal(q['postfail'], m['poststep_failed_cycles'])
          and csv_numeric_equal(q['qp_rejected'], m['qp_rejected_cycles'])
          and csv_numeric_equal(q['nonpositive_exit'], m['qp_nonpositive_exit_cycles'])
          and csv_numeric_equal(q['host_deadline_exceeded'], m['qp_deadline_exceeded_cycles'])
          and csv_numeric_equal(q['dist_box_failed'], m['dist_box_violation_cycles'])
          and csv_numeric_equal(q['poststep_dist_box_failed'],
                                m['poststep_dist_box_violation_cycles']))
    if not ok:
        raise AssertionError('%s summary does not match its raw trajectory.' % label)


def assert_trace_metrics(S, label):
    """Recompute reported trajectory scalars independently, incl. failures."""
    P = S['parameters']
    n = S['n_completed']
    rtol = 1e-10
    if not (n == S['t'].shape[0] and n >= 0):
        raise AssertionError('%s has inconsistent executed-sample length.' % label)
    if S['envelope_exit']:
        if not (n < round(P['T_end'] / P['step'])
                and not S['metrics']['empirical_success']
                and not S['metrics']['envelope_checks_passed']):
            raise AssertionError('%s exit status is invalid.' % label)
        return
    if n != round(P['T_end'] / P['step']):
        raise AssertionError('%s completed trajectory is truncated.' % label)
    err = (S['x'][:, 0:3] - S['cmd']) * RTD
    q = S['metrics']
    t = S['t'][:, 0]
    if not np.all(np.abs(q['rmse'] - np.sqrt(np.mean(err ** 2, axis=0))) <= rtol):
        raise AssertionError('%s RMSE differs.' % label)
    iss = t > 5
    if not np.all(np.abs(q['rmse_ss'] - np.sqrt(np.mean(err[iss, :] ** 2, axis=0))) <= rtol):
        raise AssertionError('%s steady RMSE differs.' % label)
    ib = (t >= 12) & (t <= 15)
    if abs(q['burst_peak'] - float(np.max(np.abs(err[ib, :])))) > rtol:
        raise AssertionError('%s burst peak differs.' % label)
    if abs(q['env_violation'] - float(np.mean(np.any(
            np.abs(S['x'][:, 0:3] - S['cmd']) > S['lam'], axis=1)))) > rtol:
        raise AssertionError('%s sampled envelope violation differs.' % label)
    idx = np.flatnonzero(S['theta'][:, 0] >= P['theta_f'] - 1e-6)
    if idx.size == 0:
        if math.isfinite(q['T_morph']):
            raise AssertionError('%s missing T_morph must be Inf.' % label)
    elif abs(q['T_morph'] - (t[idx[0]] - P['t_start'])) > rtol:
        raise AssertionError('%s T_morph differs.' % label)
    idx = np.flatnonzero(S['actuator_stopped'][:, 0])
    if idx.size == 0:
        if math.isfinite(q['T_settled']):
            raise AssertionError('%s missing T_settled must be Inf.' % label)
    elif abs(q['T_settled'] - (t[idx[0]] - P['t_start'])) > rtol:
        raise AssertionError('%s T_settled differs.' % label)
    if P['use_qp']:
        if not (q['qp_rejected_cycles'] == int(np.sum(S['qp_rejected']))
                and q['qp_timeout_cycles'] == int(np.sum(S['qp_timeout']))
                and q['qp_deadline_exceeded_cycles'] == int(np.sum(S['qp_deadline_exceeded']))):
            raise AssertionError('%s QP counts differ.' % label)
    else:
        for key in ('qp_rejected_cycles', 'qp_timeout_cycles',
                    'qp_deadline_exceeded_cycles', 'qp_nonpositive_exit_cycles',
                    'poststep_failed_cycles', 'current_cbf_failed_cycles'):
            if not math.isnan(q[key]):
                raise AssertionError('%s non-QP metrics must use the defined NaN convention.' % label)
    if P['use_qp']:
        residual_failed = (~np.isfinite(S['poststep_envelope_residual'][:, 0])
                           | (S['poststep_envelope_residual'][:, 0] > P['qp_residual_tol']))
        if not (q['poststep_residual_failed_cycles'] == int(np.sum(residual_failed))
                and q['poststep_failed_cycles'] == int(np.sum(
                    S['qp_rejected'][:, 0] | residual_failed))):
            raise AssertionError('%s post-step rejection union differs.' % label)
        if q['qp_nonpositive_exit_cycles'] != int(np.sum(S['qp_exit_status'][:, 0] <= 0)):
            raise AssertionError('%s solver-status counts differ.' % label)
        theta_start = np.concatenate([[0.0], S['theta'][:-1, 0]])
        im = (S['t_start'][:, 0] >= P['t_start']) & (theta_start < P['theta_f'] - 1e-8)
        saturation = np.any(np.abs(S['u_app']) >= 0.999 * P['u_max'], axis=1)
        if not (abs(q['sat_morph_overlap']
                    - float(np.sum(saturation & im) * P['step'])) <= rtol
                and abs(q['sat_morph_moving_overlap']
                        - float(np.sum(saturation & im & (S['v'][:, 0] > 0)) * P['step'])) <= rtol
                and abs(q['sat_morph_paused_overlap']
                        - float(np.sum(saturation & im & (S['v'][:, 0] == 0)) * P['step'])) <= rtol):
            raise AssertionError('%s saturation overlap differs.' % label)


def assert_trace_values(names, T, S, label):
    """Rebuild every physical CSV column from its explicitly exported field.
    Checks export fidelity only, not physical safety or certification."""
    P = S['parameters']
    n = S['n_completed']
    q = S['metrics']
    if len(next(iter(T.values()))) != n:
        raise AssertionError('%s has a different number of executed samples.' % label)
    if S['envelope_exit'] and n > 0:
        if not (T['failure_reason'][-1] == S['failure_reason']
                and T['failed_time_s'][-1] == S['failed_time']
                and all(c == '' for c in T['failure_reason'][:-1])
                and np.all(np.isnan(T['failed_time_s'][:-1]))):
            raise AssertionError('%s early-exit metadata differs from MAT.' % label)
    else:
        if not (text_equal(T['failure_reason'], [''] * n)
                and np.all(np.isnan(T['failed_time_s']))):
            raise AssertionError('%s completed-trace failure metadata differs from MAT.' % label)
    if not csv_numeric_equal(T['v_next_end'], S['v_next']):
        raise AssertionError('%s next-step rate differs from MAT.' % label)
    if len(TRACE_FIELD_MAP) != 37:
        raise AssertionError('Trace logical-field map is incomplete.')
    for field, key in TRACE_FIELD_MAP:
        V = np.asarray(S[key])
        if V.ndim == 1:
            V = V.reshape(-1, 1)
        if V.shape[0] != n:
            raise AssertionError('%s source length mismatch: %s.' % (label, field))
        for j in range(V.shape[1]):
            col = field if V.shape[1] == 1 else '%s_%d' % (field, j + 1)
            if col not in T:
                raise AssertionError('%s is missing exported field %s.' % (label, col))
            if not csv_numeric_equal(T[col], V[:, j]):
                raise AssertionError('%s CSV mismatch: %s.' % (label, col))
    if S['envelope_exit']:
        if not (np.all(np.isnan(q['rmse'])) and np.all(np.isnan(q['rmse_ss']))
                and math.isnan(q['burst_peak']) and math.isnan(q['env_violation'])
                and math.isnan(q['T_morph']) and math.isnan(q['T_settled'])):
            raise AssertionError('Early-exit scalar metrics must use the defined NaN convention.')
        print('TRACE_VALUES_PASS %s rows=%d columns=%d' % (label, n, len(names)))
        return
    # Independently recompute the principal scalar metrics from raw samples.
    err = (S['x'][:, 0:3] - S['cmd']) * RTD
    rtol = 1e-10
    t = S['t'][:, 0]
    if not np.all(np.abs(q['rmse'] - np.sqrt(np.mean(err ** 2, axis=0))) <= rtol):
        raise AssertionError('%s RMSE differs.' % label)
    iss = t > 5
    if not np.all(np.abs(q['rmse_ss'] - np.sqrt(np.mean(err[iss, :] ** 2, axis=0))) <= rtol):
        raise AssertionError('%s steady RMSE differs.' % label)
    ib = (t >= 12) & (t <= 15)
    if abs(q['burst_peak'] - float(np.max(np.abs(err[ib, :])))) > rtol:
        raise AssertionError('%s burst peak differs.' % label)
    if abs(q['env_violation'] - float(np.mean(np.any(
            np.abs(S['x'][:, 0:3] - S['cmd']) > S['lam'], axis=1)))) > rtol:
        raise AssertionError('%s sampled envelope violation differs.' % label)
    idx = np.flatnonzero(S['theta'][:, 0] >= P['theta_f'] - 1e-6)
    if idx.size == 0:
        if math.isfinite(q['T_morph']):
            raise AssertionError('%s missing T_morph must be Inf.' % label)
    elif abs(q['T_morph'] - (t[idx[0]] - P['t_start'])) > rtol:
        raise AssertionError('%s T_morph differs.' % label)
    if P['use_qp']:
        residual_failed = (~np.isfinite(S['poststep_envelope_residual'][:, 0])
                           | (S['poststep_envelope_residual'][:, 0] > P['qp_residual_tol']))
        if not (q['qp_rejected_cycles'] == int(np.sum(S['qp_rejected']))
                and q['qp_timeout_cycles'] == int(np.sum(S['qp_timeout']))
                and q['poststep_failed_cycles'] == int(np.sum(
                    S['qp_rejected'][:, 0] | residual_failed))):
            raise AssertionError('%s cycle counts differ.' % label)
    else:
        if not (math.isnan(q['qp_rejected_cycles'])
                and math.isnan(q['qp_timeout_cycles'])
                and math.isnan(q['poststep_failed_cycles'])):
            raise AssertionError('Non-QP trace counts must be NaN.')
    print('TRACE_VALUES_PASS %s rows=%d columns=%d' % (label, n, len(names)))


def export_campaign_evidence(root_dir=None):
    if root_dir is None:
        root_dir = ROOT_DIR
    if os.path.normcase(os.path.abspath(root_dir)) != os.path.normcase(ROOT_DIR):
        raise AssertionError('Evidence root must be the python_sim source directory.')
    stage = os.environ.get('WB_CAMPAIGN_STAGE', '')
    if stage not in ('', 'audit'):
        raise AssertionError('Evidence export must use the explicit audit stage.')
    ensure_dirs()
    A = {}
    A['audit_version'] = '31 logical MC table variables, 39 physical CSV columns'
    C = load_manifest()
    if not (C['source_unchanged'] and C['source_hash'] == C['final_source_hash']):
        raise AssertionError('The campaign final source hashes are incomplete or inconsistent.')
    if current_hashes(C) != C['source_hash']:
        raise AssertionError('Current source files differ from the audited campaign.')
    # Bind every later paper scalar to this exact source manifest.
    A['source_manifest'] = C

    files = ['r2_summary', 'r2_gate_summary', 'r2_sensitivity', 'r2_timing',
             'r2_burstgap', 'r2_morphmodel', 'r2_montecarlo', 'r2_overrun',
             'r2_actuator', 'r2_numerical_regression', 'r2_certificate']
    for fname in files:
        L = load_result(_res(fname))
        f = [k for k in L if k != 'source_manifest']
        if len(f) != 1:
            raise AssertionError('%s must have one named result structure.' % fname)
        value = L[f[0]]
        if not (isinstance(value, dict) and 'source_manifest' in value):
            raise AssertionError('%s lacks a source manifest.' % fname)
        if not (value['source_manifest']['source_hash'] == C['source_hash']
                and value['source_manifest']['source_files'] == C['source_files']):
            raise AssertionError('%s has stale source hashes.' % fname)
    A['same_source'] = True

    # ---- raw principal trajectories, not just aggregate summaries ----
    for name in BASELINE_NAMES:
        for tag in ('nom', 'stress'):
            label = '%s %s' % (tag, name)
            raw = load_result(_res('r2_%s_%s' % (tag, name)))
            assert_manifest_entry(raw['S'], C, label)
            assert_trace_metrics(raw['S'], label)
            R = load_result(_res('r2_summary'))['R']
            assert_principal_summary(R[tag][name], raw['S'], label)

    # ---- critic gating members ----
    for gn in GATE_NAMES:
        raw = load_result(_res('r2_gate_%s' % gn))
        assert_manifest_entry(raw['S'], C, gn)
        assert_trace_metrics(raw['S'], gn)
        member = load_result(_res('r2_gate_member_%s' % gn))
        if not (list(member['G'].keys()) == [gn]
                and member['source_manifest']['source_hash'] == C['source_hash']):
            raise AssertionError('An independent critic member is mixed or stale: %s.' % gn)
        G = load_result(_res('r2_gate_summary'))['G']
        q = G[gn]
        if not gate_struct_equal(q, member['G'][gn]):
            raise AssertionError('The merged critic summary differs from member %s.' % gn)
        if q['failed'] != raw['S']['envelope_exit']:
            raise AssertionError('Critic failure status differs: %s.' % gn)
        if not q['failed']:
            S = raw['S']
            if not (csv_numeric_equal(q['rmse_ss'], S['metrics']['rmse_ss'])
                    and q['Wnorm_max'] == float(np.max(S['Wnorm']))
                    and q['dB_rms'] == float(np.sqrt(np.mean(S['delta_B'] ** 2)))
                    and q['dev_mean'] == float(np.mean(S['dev']))
                    and q['gate_off'] == S['metrics']['gate_off_frac']):
                raise AssertionError('Critic summary does not match its raw trajectory: %s.' % gn)

    # ---- sensitivity members ----
    for nm in SENS_NAMES:
        L = load_result(_res('r2_sensitivity_%s' % nm))
        if not ('source_manifest' in L and 'Sv_member' in L
                and list(L['Sv_member'].keys()) == [nm]):
            raise AssertionError('Incomplete or mixed sensitivity member %s.' % nm)
        if L['source_manifest']['source_hash'] != C['source_hash']:
            raise AssertionError('Stale sensitivity member %s.' % nm)
        for j in range(1, 10):
            raw = load_result(_res('r2_sensitivity_%s_%02d' % (nm, j)))
            label = '%s %d' % (nm, j)
            assert_manifest_entry(raw['S'], C, label)
            assert_trace_metrics(raw['S'], label)
            q = L['Sv_member'][nm]
            m = raw['S']['metrics']
            if not (csv_numeric_equal(q['rmse'][j - 1, :], m['rmse_ss'])
                    and csv_numeric_equal(q['T_morph'][j - 1], m['T_morph'])
                    and csv_numeric_equal(q['T_settled'][j - 1], m['T_settled'])
                    and csv_numeric_equal(q['env'][j - 1], m['env_violation'])
                    and csv_numeric_equal(q['burst_peak'][j - 1], m['burst_peak'])
                    and q['checks_passed'][j - 1] == m['envelope_checks_passed']
                    and q['empirical_success'][j - 1] == m['empirical_success']
                    and q['actuator_settled'][j - 1] == m['actuator_settled']):
                raise AssertionError('Sensitivity summary mismatch: %s point %d.' % (nm, j))
        Ltotal = load_result(_res('r2_sensitivity'))
        if not nan_safe_equal(Ltotal['Sv'][nm], L['Sv_member'][nm]):
            raise AssertionError('The merged sensitivity aggregate differs from member %s.' % nm)

    # ---- Monte Carlo: 200 production trials with retained raw files ----
    MC = load_result(_res('r2_montecarlo'))['MC']
    if not (len(MC['success']) == 200 and MC['campaign_kind'] == 'production'
            and np.array_equal(MC['success'], MC['empirical_success'])
            and len(MC['trial_run_timestamp']) == 200):
        raise AssertionError('Incomplete or non-production MC batch.')
    if not (len(MC['raw_trial_files']) == 200
            and all(f != '' for f in MC['raw_trial_files'])):
        raise AssertionError('Every production Monte Carlo trial must retain its raw trajectory.')
    for i in range(1, 201):
        raw = load_result(MC['raw_trial_files'][i - 1])
        if not nan_safe_equal(raw['Psample'], MC['trial_parameters'][i - 1]):
            raise AssertionError('Raw Monte Carlo trial %d has different sampled parameters.' % i)
        label = 'MC trial %d' % i
        assert_manifest_entry(raw['S'], C, label)
        assert_trace_metrics(raw['S'], label)
        m = raw['S']['metrics']
        lhs = np.concatenate([MC['rmse'][i - 1, :], MC['rmse_ss'][i - 1, :]])
        rhs = np.concatenate([_ascol(m['rmse']), _ascol(m['rmse_ss'])])
        scalars_mc = [MC['T_morph'][i - 1], MC['T_settled'][i - 1],
                      MC['env_viol'][i - 1], MC['qp_p99'][i - 1],
                      MC['delta_max'][i - 1], MC['qp_failed'][i - 1],
                      MC['qp_timeout'][i - 1], MC['qp_nonpositive_exit'][i - 1],
                      MC['qp_deadline_exceeded'][i - 1],
                      MC['current_cbf_failed'][i - 1], MC['poststep_failed'][i - 1],
                      MC['qp_rejected'][i - 1], MC['dist_box_failed'][i - 1],
                      MC['poststep_dist_box_failed'][i - 1],
                      MC['sat_morph_overlap'][i - 1],
                      MC['sat_morph_moving_overlap'][i - 1],
                      MC['sat_morph_paused_overlap'][i - 1]]
        scalars_m = [m['T_morph'], m['T_settled'], m['env_violation'],
                     m['qp_time_p99_ms'], m['delta_max'], m['qp_failed_cycles'],
                     m['qp_timeout_cycles'], m['qp_nonpositive_exit_cycles'],
                     m['qp_deadline_exceeded_cycles'], m['current_cbf_failed_cycles'],
                     m['poststep_failed_cycles'], m['qp_rejected_cycles'],
                     m['dist_box_violation_cycles'],
                     m['poststep_dist_box_violation_cycles'],
                     m['sat_morph_overlap'], m['sat_morph_moving_overlap'],
                     m['sat_morph_paused_overlap']]
        if not (csv_numeric_equal(lhs, rhs)
                and csv_numeric_equal(scalars_mc, scalars_m)
                and MC['checks_passed'][i - 1] == m['envelope_checks_passed']
                and MC['empirical_success'][i - 1] == m['empirical_success']
                and MC['certified'][i - 1] == m['envelope_certified']
                and MC['envelope_exit'][i - 1] == m['envelope_exit']):
            raise AssertionError('Raw Monte Carlo metrics differ from aggregate trial %d.' % i)
    succ = MC['success']
    A['montecarlo'] = {
        'N': len(succ), 'successes': int(np.sum(succ)),
        'checks': int(np.sum(MC['checks_passed'])),
        'envelope_exits': int(np.sum(MC['envelope_exit'])),
        'certified': int(np.sum(MC['certified'])),
        'settled': int(np.sum(MC['actuator_settled'])),
        'T_morph_mean': float(np.nanmean(MC['T_morph'][succ])),
        'T_morph_max': float(np.nanmax(MC['T_morph'][succ])),
        'T_settled_max': float(np.nanmax(MC['T_settled'][succ])),
        'rmse_mean': np.nanmean(MC['rmse'], axis=0),
        'rmse_std': np.nanstd(MC['rmse'], axis=0, ddof=1),
        'rmse_ss_mean': np.nanmean(MC['rmse_ss'], axis=0),
        'rmse_ss_std': np.nanstd(MC['rmse_ss'], axis=0, ddof=1),
        'sat_overlap_mean': float(np.nanmean(MC['sat_morph_overlap'])),
        'sat_overlap_max': float(np.nanmax(MC['sat_morph_overlap'])),
    }
    names, T = read_trace_csv(_tr('montecarlo_trials.csv'))
    # 31 logical table variables expand to 39 physical CSV columns.
    if not (len(names) == 39 and len(T['trial']) == len(succ)
            and len(set(names)) == 39
            and text_equal(T['trial_run_timestamp'], MC['trial_run_timestamp'])
            and text_equal(T['failure_reason'], MC['failure_reason'])
            and np.array_equal(T['trial'], np.arange(1, len(succ) + 1))
            and csv_numeric_equal(
                _concat_cols([T['perturbation_%d' % j] for j in range(1, 6)]), MC['pert'])
            and csv_numeric_equal(
                _concat_cols([T['rmse_deg_%d' % j] for j in range(1, 4)]), MC['rmse'])
            and csv_numeric_equal(
                _concat_cols([T['rmse_ss_deg_%d' % j] for j in range(1, 4)]), MC['rmse_ss'])
            and csv_numeric_equal(T['T_morph_s'], MC['T_morph'])
            and csv_numeric_equal(T['T_settled_s'], MC['T_settled'])
            and np.array_equal(T['envelope_checks_passed'], MC['checks_passed'])
            and np.array_equal(T['empirical_success'], MC['empirical_success'])
            and np.array_equal(T['certificate_pass'], MC['certified'])
            and csv_numeric_equal(T['env_violation'], MC['env_viol'])
            and csv_numeric_equal(T['qp_p99_ms'], MC['qp_p99'])
            and csv_numeric_equal(T['delta_s_max'], MC['delta_max'])
            and np.array_equal(T['morphing_completed'], MC['morphing_completed'])
            and np.array_equal(T['actuator_settled'], MC['actuator_settled'])
            and np.array_equal(T['envelope_exit'], MC['envelope_exit'])
            and csv_numeric_equal(T['qp_failed_cycles'], MC['qp_failed'])
            and csv_numeric_equal(T['qp_timeout_cycles'], MC['qp_timeout'])
            and csv_numeric_equal(T['qp_nonpositive_exit_cycles'], MC['qp_nonpositive_exit'])
            and csv_numeric_equal(T['host_deadline_exceeded_cycles'], MC['qp_deadline_exceeded'])
            and csv_numeric_equal(T['current_cbf_fail_cycles'], MC['current_cbf_failed'])
            and csv_numeric_equal(T['poststep_failed_cycles'], MC['poststep_failed'])
            and csv_numeric_equal(T['qp_rejected_cycles'], MC['qp_rejected'])
            and csv_numeric_equal(T['dist_box_failed_cycles'], MC['dist_box_failed'])
            and csv_numeric_equal(T['poststep_dist_box_failed_cycles'], MC['poststep_dist_box_failed'])
            and np.array_equal(T['host_deadline_compliant'], MC['deadline_pass'])
            and csv_numeric_equal(T['failed_time_s'], MC['failed_time'])
            and csv_numeric_equal(T['sat_morph_overlap_s'], MC['sat_morph_overlap'])
            and csv_numeric_equal(T['sat_morph_moving_overlap_s'], MC['sat_morph_moving_overlap'])
            and csv_numeric_equal(T['sat_morph_paused_overlap_s'], MC['sat_morph_paused_overlap'])):
        raise AssertionError('MC CSV schema or any per-trial logical field does not match this campaign.')
    A['montecarlo_csv'] = _table_schema(names, len(T['trial']))
    A['montecarlo_csv']['logical_table_variables'] = 31

    # ---- trajectory CSVs (58 physical columns each) ----
    for fname in ('nominal_cycles.csv', 'stress_cycles.csv', 'early_exit_cycles.csv'):
        names, T = read_trace_csv(_tr(fname))
        if not (len(names) == 58 and len(set(names)) == 58):
            raise AssertionError('A trajectory CSV schema is incomplete.')
        if fname == 'early_exit_cycles.csv':
            S = load_result(_res('r2_early_exit'))['Se']
            assert_manifest_entry(S, C, 'early exit')
            if not (S['envelope_exit'] and S['n_completed'] > 0
                    and len(T['t_end']) == S['n_completed']
                    and T['failed_time_s'][-1] == S['failed_time']):
                raise AssertionError('The early-exit trace is not an actual truncated trajectory.')
            if not (T['failure_reason'][-1] != ''
                    and all(c == '' for c in T['failure_reason'][:-1])):
                raise AssertionError('Early-exit failure metadata is inconsistent.')
        else:
            S = load_result(_res('r2_' + fname.replace('_cycles.csv', '')))['S']
            if not (not S['envelope_exit'] and len(T['t_end']) == S['n_completed']):
                raise AssertionError('A completed trace does not match its trajectory.')
        assert_trace_values(names, T, S, fname)
        key = fname.replace('.', '_')
        A[key] = _table_schema(names, len(T['t_end']))

    # ---- comparison.csv ----
    R = load_result(_res('r2_summary'))['R']
    rows = []
    for name in BASELINE_NAMES:
        for tag in ('nom', 'stress'):
            q = R[tag][name]
            rows.append([tag, name, q['failed'], q['T_morph'], q['T_settled'],
                         q['rmse_ss'][0], q['rmse_ss'][1], q['rmse_ss'][2],
                         q['burst_peak'], q['sat_morph'], q['empirical_success'],
                         q['checks_passed'], q['certified'], q['qp_rejected']])
    comp_names = ['scenario', 'method', 'failed', 'T_morph_s', 'T_settled_s',
                  'rmse_ss_roll_deg', 'rmse_ss_pitch_deg', 'rmse_ss_yaw_deg',
                  'burst_peak_deg', 'sat_morph_s', 'empirical_success',
                  'checks_passed', 'certified', 'qp_rejected_cycles']
    write_trace_csv(_tr('comparison.csv'),
                    [(nm, [r[j] for r in rows]) for j, nm in enumerate(comp_names)])

    # ---- critic_ablation.csv ----
    G = load_result(_res('r2_gate_summary'))['G']
    grow = []
    for gn in GATE_NAMES:
        q = G[gn]
        grow.append([gn, q['failed'], q['rmse_ss'][0], q['rmse_ss'][1],
                     q['rmse_ss'][2], q['T_morph'], q['Wnorm_max'], q['dB_rms'],
                     q['dev_mean'], q['gate_off']])
    gate_csv_names = ['variant', 'failed', 'roll_rmse_ss_deg', 'pitch_rmse_ss_deg',
                      'yaw_rmse_ss_deg', 'T_morph_s', 'Wnorm_max', 'bellman_rms',
                      'mean_deviation_Nm', 'gate_off_fraction']
    write_trace_csv(_tr('critic_ablation.csv'),
                    [(nm, [r[j] for r in grow]) for j, nm in enumerate(gate_csv_names)])

    # ---- sensitivity CSVs ----
    Sv = load_result(_res('r2_sensitivity'))['Sv']
    A['sensitivity'] = {}
    for nm in SENS_NAMES:
        q = Sv[nm]
        n = len(q['vals'])
        if not (q['rmse'].shape == (n, 3) and len(q['T_morph']) == n
                and len(q['T_settled']) == n):
            raise AssertionError('Incomplete sensitivity sweep %s.' % nm)
        cols = [('value', _ascol(q['vals'])), ('rmse_ss_deg', q['rmse']),
                ('T_morph_s', _ascol(q['T_morph'])),
                ('T_settled_s', _ascol(q['T_settled'])),
                ('env_violation', _ascol(q['env'])),
                ('burst_peak_deg', _ascol(q['burst_peak'])),
                ('checks_passed', q['checks_passed']),
                ('empirical_success', q['empirical_success']),
                ('actuator_settled', q['actuator_settled']),
                ('slew_error', _ascol(q['slew_error']))]
        write_trace_csv(_tr('sensitivity_%s.csv' % nm), cols)
        A['sensitivity'][nm] = {
            'n': n,
            'T_morph_range': [float(np.min(q['T_morph'])), float(np.max(q['T_morph']))],
            'T_settled_range': [float(np.min(q['T_settled'])), float(np.max(q['T_settled']))],
            'successes': int(np.sum(q['empirical_success'])),
            'checks': int(np.sum(q['checks_passed'])),
            'settled': int(np.sum(q['actuator_settled'])),
        }

    # ---- actuator grid ----
    AM = load_result(_res('r2_actuator'))['AM']['table']
    for tm in (0, 75, 150, 300, 600):
        raw = load_result(_res('r2_actuator_%d' % tm))
        label = 'actuator %d' % tm
        assert_manifest_entry(raw['S'], C, label)
        assert_trace_metrics(raw['S'], label)
        sel = np.flatnonzero(np.array(AM['tau_m_s'], dtype=float) * 1000 == tm)
        if not (sel.size == 1
                and AM['T_morph_s'][sel[0]] == raw['S']['metrics']['T_morph']
                and AM['T_settled_s'][sel[0]] == raw['S']['metrics']['T_settled']
                and AM['empirical_success'][sel[0]] == raw['S']['metrics']['empirical_success']
                and AM['envelope_checks_passed'][sel[0]] == raw['S']['metrics']['envelope_checks_passed']):
            raise AssertionError('Actuator summary differs from its raw trajectory: %d.' % tm)
    am_names = list(AM.keys())
    write_trace_csv(_tr('actuator_grid.csv'),
                    [(nm, AM[nm]) for nm in am_names])
    if not (len(AM['tau_m_s']) == 5 and all(AM['actuator_settled'])
            and all(np.array(AM['slew_error_deg_s2'], dtype=float) == 0)):
        raise AssertionError('Actuator grid is incomplete or violates its slew bound.')
    A['actuator'] = {nm: list(AM[nm]) for nm in am_names}

    # ---- scheduler: assemble four independently executed groups ----
    amps = [0.5, 0.8, 1.0, 1.11]
    all_rows = []
    for a in amps:
        part_file = 'r2_scheduler_a%d' % round(100 * a)
        part = load_result(_res(part_file))['SC']
        for f in (0.5, 1, 2, 4):
            for mode in ('margin', 'rg'):
                raw = load_result(_res('r2_sched_%s_a%d_f%d'
                                       % (mode, round(100 * a), round(10 * f))))
                label = '%s %.2f %.1f' % (mode, a, f)
                assert_manifest_entry(raw['S'], C, label)
                assert_trace_metrics(raw['S'], label)
                S = raw['S']
                q = S['metrics']
                hits = [k for k, rec in enumerate(part['rows'])
                        if rec[0] == a and rec[1] == f and rec[2] == mode]
                if len(hits) != 1:
                    raise AssertionError('Scheduler record is missing or duplicated.')
                expected = [a, f, mode, q['rmse_ss'][0], q['burst_peak'],
                            q['T_morph'], q['env_violation'], q['qp_failed_cycles'],
                            q['sat_morph_overlap'],
                            float(np.sum(np.abs(np.diff(S['v'][:, 0])))),
                            float(np.sum(np.abs(np.diff(S['margin'][:, 0])))),
                            float(np.mean(np.abs(S['margin'][:, 0]) < S['parameters']['m0'])),
                            q['empirical_success'], q['envelope_checks_passed'],
                            q['envelope_certified'], q['qp_rejected_cycles'],
                            q['qp_nonpositive_exit_cycles'],
                            q['qp_deadline_exceeded_cycles'],
                            q['current_cbf_failed_cycles'], q['poststep_failed_cycles'],
                            q['dist_box_violation_cycles'],
                            q['poststep_dist_box_violation_cycles']]
                if not nan_safe_equal(part['rows'][hits[0]], expected):
                    raise AssertionError('Scheduler aggregate differs from its raw trajectory.')
        if not ('source_manifest' in part
                and part['source_manifest']['source_hash'] == C['source_hash']
                and part['source_manifest']['source_files'] == C['source_files']):
            raise AssertionError('%s is missing or has stale source hashes.' % part_file)
        if not (len(part['rows']) == 8 and all(rec[0] == a for rec in part['rows'])):
            raise AssertionError('%s does not contain its complete amplitude group.' % part_file)
        all_rows.extend(part['rows'])
    SC = scheduler_table_export(all_rows)
    Q = SC['table']
    if not (len(Q['amplitude']) == 32 and len(Q) == 22
            and len(set(Q.keys())) == 22):
        raise AssertionError('The scheduler aggregate must contain 32 unique complete records.')
    for a in amps:
        for f in (0.5, 1, 2, 4):
            for mode in ('margin', 'rg'):
                cnt = sum(1 for k in range(32)
                          if Q['amplitude'][k] == a and Q['frequency'][k] == f
                          and Q['scheduler'][k] == mode)
                if cnt != 1:
                    raise AssertionError('A scheduler amplitude/frequency/mode record is missing or duplicated.')
    SC['source_manifest'] = C
    SC['status'] = 'audited same-source aggregate; conditional numerical evidence'
    save_result(_res('r2_scheduler_stress'), SC=SC)
    # scheduler_table_export already wrote traceability/scheduler_stress.csv
    margin = np.array([s == 'margin' for s in Q['scheduler']])
    rg = np.array([s == 'rg' for s in Q['scheduler']])
    succq = np.array(Q['empirical_success'], dtype=bool)
    chkq = np.array(Q['envelope_checks'], dtype=bool)
    certq = np.array(Q['envelope_certified'], dtype=bool)
    A['scheduler'] = {
        'rows': len(Q['amplitude']),
        'margin_success': int(np.sum(succq & margin)),
        'rg_success': int(np.sum(succq & rg)),
        'margin_checks': int(np.sum(chkq & margin)),
        'rg_checks': int(np.sum(chkq & rg)),
        'certified': int(np.sum(certq)),
    }

    # ---- imposed holds ----
    TO = load_result(_res('r2_overrun'))['TO']
    A['timeout'] = {}
    trow = []
    for d in (1, 3, 8):
        raw = load_result(_res('r2_overrun_%d' % d))
        S = raw['S']
        label = 'imposed hold %d' % d
        assert_manifest_entry(S, C, label)
        assert_trace_metrics(S, label)
        if not (int(np.sum(S['qp_timeout'])) == d
                and S['n_completed'] >= 2400 + d
                and np.all(S['qp_timeout'][2400:2400 + d, 0])
                and np.all(S['qp_rejected'][2400:2400 + d, 0])
                and not np.any(S['cycle_checks_passed'][2400:2400 + d, 0])):
            raise AssertionError('The imposed hold does not match its requested cycles.')
        if d > 1:
            if not np.all(S['u_app'][2401:2400 + d, :]
                          == S['u_app'][2400:2399 + d, :]):
                raise AssertionError('An imposed hold does not retain the preceding physical torque.')
        f = 'n%d' % d
        q = dict(TO[f])
        if not (q['uncertified'] == S['metrics']['qp_failed_cycles']
                and q['poststep_failed'] == S['metrics']['poststep_failed_cycles']
                and q['max_env_delta'] == S['metrics']['delta_env_max']):
            raise AssertionError('Imposed-hold summary differs from its raw trajectory: %d.' % d)
        q['poststep_residual_only'] = S['metrics']['poststep_residual_failed_cycles']
        q['nonpositive_status'] = S['metrics']['qp_nonpositive_exit_cycles']
        q['envelope_exit'] = S['envelope_exit']
        A['timeout'][f] = q
        trow.append([d, q['env_viol'], q['uncertified'], q['max_env_delta'],
                     q['poststep_failed'], q['poststep_residual_only'],
                     q['nonpositive_status']])
    to_names = ['imposed_hold_cycles', 'envelope_violation', 'uncertified_cycles',
                'max_envelope_residual', 'poststep_failed_cycles',
                'poststep_residual_failed_cycles', 'nonpositive_status_cycles']
    write_trace_csv(_tr('timeout_summary.csv'),
                    [(nm, [r[j] for r in trow]) for j, nm in enumerate(to_names)])

    # ---- burst gaps ----
    B = load_result(_res('r2_burstgap'))['B']
    A['burstgap'] = {}
    for k in range(1, 5):
        q = B['gap%d' % k]
        A['burstgap']['gap%d' % k] = q
        raw = load_result(_res('r2_burstgap_%d' % k))
        label = 'burst gap %d' % k
        assert_manifest_entry(raw['S'], C, label)
        assert_trace_metrics(raw['S'], label)
        m = raw['S']['metrics']
        if not (csv_numeric_equal(q['rmse_ss'], m['rmse_ss'])
                and csv_numeric_equal(q['T_morph'], m['T_morph'])
                and csv_numeric_equal(q['T_settled'], m['T_settled'])
                and csv_numeric_equal(q['env'], m['env_violation'])
                and q['checks_passed'] == m['envelope_checks_passed']
                and q['empirical_success'] == m['empirical_success']):
            raise AssertionError('Burst-gap summary differs from its raw trajectory: %d.' % k)

    # ---- morph models ----
    M = load_result(_res('r2_morphmodel'))['M']
    for nm in ('linear', 'saturating', 'hysteretic', 'worst_corner'):
        raw = load_result(_res('r2_morphmodel_%s' % nm))
        label = 'morph model %s' % nm
        assert_manifest_entry(raw['S'], C, label)
        assert_trace_metrics(raw['S'], label)
        q = M[nm]
        m = raw['S']['metrics']
        if not (csv_numeric_equal(q['rmse_ss'], m['rmse_ss'])
                and csv_numeric_equal(q['T_morph'], m['T_morph'])
                and csv_numeric_equal(q['T_settled'], m['T_settled'])
                and csv_numeric_equal(q['env'], m['env_violation'])
                and csv_numeric_equal(q['burst_peak'], m['burst_peak'])
                and q['checks_passed'] == m['envelope_checks_passed']
                and q['empirical_success'] == m['empirical_success']):
            raise AssertionError('Morph-model summary differs from its raw trajectory: %s.' % nm)
    A['morphmodel'] = M

    # ---- nominal / stress scalar digest ----
    for tag in ('nominal', 'stress'):
        S = load_result(_res('r2_%s' % tag))['S']
        assert_manifest_entry(S, C, tag)
        q = S['metrics']
        A[tag] = {
            'T_morph': q['T_morph'], 'T_settled': q['T_settled'],
            'rmse_ss': q['rmse_ss'], 'burst_peak': q['burst_peak'],
            'success': q['empirical_success'], 'checks': q['envelope_checks_passed'],
            'certified': q['envelope_certified'], 'sat_morph': q['sat_morph_overlap'],
            'sat_moving': q['sat_morph_moving_overlap'],
            'sat_paused': q['sat_morph_paused_overlap'],
            'delta_max': q['delta_max'], 'rejected': q['qp_rejected_cycles'],
            'nonpositive': q['qp_nonpositive_exit_cycles'],
            'host_overruns': q['qp_deadline_exceeded_cycles'],
            'min_margin': float(np.min(S['margin'])),
            'min_rate': float(np.min(S['v'])), 'max_rate': float(np.max(S['v'])),
            'rate_TV': float(np.sum(np.abs(np.diff(S['v'][:, 0])))),
            'theta_final': float(S['theta'][-1, 0]),
        }

    # ---- timing ----
    A['timing'] = load_result(_res('r2_timing'))['T']
    L = load_result(_res('r2_nom_P0_proposed'))
    assert_manifest_entry(L['S'], C, 'timing input')
    qt = 1000.0 * L['S']['qp_time'][:, 0]
    if not (A['timing']['n'] == qt.size
            and A['timing']['mean'] == float(np.mean(qt))
            and A['timing']['p95'] == prctile(qt, 95)
            and A['timing']['p99'] == prctile(qt, 99)
            and A['timing']['max'] == float(np.max(qt))
            and A['timing']['host_overrun_cycles'] == int(np.sum(L['S']['qp_deadline_exceeded']))
            and A['timing']['rejected_cycles'] == L['S']['metrics']['qp_rejected_cycles']
            and A['timing']['nonpositive_exit_cycles'] == L['S']['metrics']['qp_nonpositive_exit_cycles']):
        raise AssertionError('Timing summary does not match its raw trajectory.')
    if not (np.all(np.isfinite(L['S']['qp_time'])) and np.all(L['S']['qp_time'] >= 0)
            and A['timing']['n'] == L['S']['n_completed']):
        raise AssertionError('Every formal cycle must have a finite nonnegative host-time sample.')

    # ---- certificate NaN discipline ----
    r = load_result(_res('r2_certificate'))['r']
    if not (math.isnan(r['completion_bound'])
            and math.isnan(r['smallgain_spectral_radius'])
            and math.isnan(r['initial_recovery_bound'])
            and np.all(np.isnan(r['Dbar_body_dot']))):
        raise AssertionError('Unavailable analytical quantities must not be filled from trajectories.')
    A['certificate'] = r
    A['gating'] = load_result(_res('r2_gate_summary'))['G']

    save_result(_tr('campaign_evidence_audit'), A=A)
    mc_cols = [(k, v) for k, v in A['montecarlo'].items()]
    write_trace_csv(_tr('montecarlo_summary.csv'),
                    [(k, np.asarray(v, dtype=object).reshape(1, -1)
                      if isinstance(v, np.ndarray) else [v])
                     for k, v in mc_cols])
    for key in ('montecarlo', 'nominal', 'stress', 'scheduler', 'timeout', 'timing'):
        print('%s: %s' % (key, A[key]))
    print('CAMPAIGN_EVIDENCE_AUDIT_PASS')
    return A


if __name__ == '__main__':
    export_campaign_evidence()