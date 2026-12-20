"""Stable campaign stage entry (port of run_campaign_stable.m).

The MATLAB launcher needed a GBK batch wrapper to survive Chinese paths
and an R2021a heap fault; the Python port needs neither. Stage selection
uses the same WB_* environment variables so existing host orchestration
keeps working. Default stage: deterministic regression establishing a
fresh source manifest before any production experiment is accepted.

Every successful exit independently rechecks the frozen source list and
prints STABLE_STAGE_SOURCE_RECHECK_PASS.
"""
import math
import os
import sys

import numpy as np

from evidence_io import (ROOT_DIR, RESULT_DIR, TRACE_DIR, ensure_dirs,
                         load_result, load_manifest, current_hashes,
                         csv_numeric_equal, nan_safe_equal, read_trace_csv)

VALID_STAGES = {
    'regression', 'nominal', 'baselines', 'battery', 'mc', 'scheduler',
    'scheduler_merge', 'timeout', 'actuator', 'export', 'audit',
    'sensitivity', 'sensitivity_member', 'sensitivity_merge',
    'gating_member', 'gating_merge', 'mc_chunk', 'mc_merge',
    'inspect_chunks', 'paper_report',
}
VALID_SWEEPS = {'G0_noADP', 'G1_ADPnoQP', 'G2_QPnoGate', 'G3_softGate',
                'G4_hardFreeze', 'u_max', 'd1', 'burst_dur', 'burst_t0',
                'obs_bias', 'tau_m'}


def _res(name):
    return os.path.join(RESULT_DIR, name)


def _tr(name):
    return os.path.join(TRACE_DIR, name)


def _env(name):
    return os.environ.get(name, '')


def inspect_chunks():
    C = load_manifest()
    for first in range(1, 201, 20):
        last = first + 19
        file = _res('r2_mc_chunk_%03d_%03d' % (first, last))
        if not os.path.isfile(file + '.npz'):
            raise AssertionError('MC chunk missing: %d--%d.' % (first, last))
        Q = load_result(file)['MC']
        idx = list(range(first, last + 1))
        if not (Q['chunk_complete'] and Q['trial_range'] == [first, last]
                and Q['chunk_indices'] == idx
                and nan_safe_equal(Q['base_parameters'], C['parameters'])
                and Q['campaign_kind'] == 'production' and Q['seed'] == 2026):
            raise AssertionError('MC chunk %d--%d is invalid.' % (first, last))
        if not (Q['source_manifest']['source_hash'] == C['source_hash']
                and Q['source_manifest']['source_files'] == C['source_files']):
            raise AssertionError('MC chunk %d--%d has stale hashes.' % (first, last))
        for i in idx:
            if not (Q['failure_reason'][i - 1] != 'not run'
                    and Q['trial_run_timestamp'][i - 1] != ''
                    and Q['raw_trial_files'][i - 1] != ''
                    and os.path.isfile(Q['raw_trial_files'][i - 1])
                    and Q['success'][i - 1] == Q['empirical_success'][i - 1]
                    and (not Q['success'][i - 1] or Q['failure_reason'][i - 1] == '')
                    and (not Q['success'][i - 1]
                         or (math.isfinite(Q['T_morph'][i - 1])
                             and math.isfinite(Q['T_settled'][i - 1])
                             and Q['checks_passed'][i - 1]))):
                raise AssertionError('MC chunk %d--%d has incomplete or inconsistent trial %d.'
                                     % (first, last, i))
        print('MC_FILE_PASS %d--%d success=%d checks=%d'
              % (first, last, int(np.sum(Q['success'][first - 1:last])),
                 int(np.sum(Q['checks_passed'][first - 1:last]))))


def paper_report():
    import json
    A = load_result(_tr('campaign_evidence_audit'))['A']
    R = load_result(_res('r2_summary'))['R']
    MC = load_result(_res('r2_montecarlo'))['MC']
    C = load_manifest()
    if not (nan_safe_equal(A['source_manifest'], C)
            and nan_safe_equal(R['source_manifest'], C)
            and nan_safe_equal(MC['source_manifest'], C)):
        raise AssertionError('Paper report inputs are not bound to the current campaign manifest.')
    names = ['B1_fixedSMC', 'B2_obsSMC', 'B3_composite', 'B4_QPnoSched',
             'B5_AW', 'B6_RG', 'A1_noSched', 'A2_noGate', 'A3_noObs', 'P0_proposed']
    for name in names:
        for tag in ('nom', 'stress'):
            L = load_result(_res('r2_%s_%s' % (tag, name)))
            S, P = L['S'], L['P']
            q = R[tag][name]
            m = S['metrics']
            if not nan_safe_equal(S['source_manifest'], C):
                raise AssertionError('Principal raw trajectory has a stale manifest: %s %s.'
                                     % (tag, name))
            if not (q['failed'] == S['envelope_exit']
                    and q['checks_passed'] == bool(P['use_qp'] and m['envelope_checks_passed'])
                    and q['empirical_success'] == m['empirical_success']
                    and q['certified'] == m['envelope_certified']):
                raise AssertionError('Principal summary status mismatch: %s %s.' % (tag, name))
            if not q['failed']:
                for field in ('rmse_ss', 'burst_peak', 'T_morph', 'T_settled'):
                    if not csv_numeric_equal(q[field], m[field]):
                        raise AssertionError('Principal summary does not match its raw trajectory.')
                if not (csv_numeric_equal(q['qp_rejected'], m['qp_rejected_cycles'])
                        and csv_numeric_equal(q['sat_morph'], m['sat_morph_overlap'])
                        and csv_numeric_equal(q['host_deadline_exceeded'],
                                              m['qp_deadline_exceeded_cycles'])):
                    raise AssertionError('Principal summary counts mismatch.')
    _, T = read_trace_csv(_tr('comparison.csv'))
    for j in range(len(T['scenario'])):
        q = R[T['scenario'][j]][T['method'][j]]
        if not (T['failed'][j] == q['failed']
                and csv_numeric_equal(T['T_morph_s'][j], q['T_morph'])
                and csv_numeric_equal(T['T_settled_s'][j], q['T_settled'])
                and csv_numeric_equal(T['sat_morph_s'][j], q['sat_morph'])
                and T['empirical_success'][j] == q['empirical_success']
                and T['checks_passed'][j] == q['checks_passed']
                and T['certified'][j] == q['certified']
                and csv_numeric_equal(T['qp_rejected_cycles'][j], q['qp_rejected'])):
            raise AssertionError('comparison.csv row %d mismatch.' % (j + 1))
        if not q['failed']:
            if not csv_numeric_equal(
                    [T['rmse_ss_roll_deg'][j], T['rmse_ss_pitch_deg'][j],
                     T['rmse_ss_yaw_deg'][j], T['burst_peak_deg'][j]],
                    np.concatenate([np.asarray(q['rmse_ss']), [q['burst_peak']]])):
                raise AssertionError('comparison.csv RMSE row %d mismatch.' % (j + 1))
    G = load_result(_res('r2_gate_summary'))['G']
    _, T = read_trace_csv(_tr('critic_ablation.csv'))
    for j in range(len(T['variant'])):
        q = G[T['variant'][j]]
        S = load_result(_res('r2_gate_%s' % T['variant'][j]))['S']
        if not (csv_numeric_equal(q['rmse_ss'], S['metrics']['rmse_ss'])
                and q['Wnorm_max'] == float(np.max(S['Wnorm']))
                and q['dB_rms'] == float(np.sqrt(np.mean(S['delta_B'] ** 2)))
                and q['dev_mean'] == float(np.mean(S['dev']))
                and q['gate_off'] == S['metrics']['gate_off_frac']):
            raise AssertionError('Critic summary mismatch: %s.' % T['variant'][j])
        if not (csv_numeric_equal([T['roll_rmse_ss_deg'][j], T['pitch_rmse_ss_deg'][j],
                                   T['yaw_rmse_ss_deg'][j]], q['rmse_ss'])
                and csv_numeric_equal(T['Wnorm_max'][j], q['Wnorm_max'])
                and csv_numeric_equal(T['bellman_rms'][j], q['dB_rms'])
                and csv_numeric_equal(T['mean_deviation_Nm'][j], q['dev_mean'])
                and csv_numeric_equal(T['gate_off_fraction'][j], q['gate_off'])):
            raise AssertionError('critic_ablation.csv row %d mismatch.' % (j + 1))
    print('RAW_SUMMARY_CSV_CROSSCHECK_PASS')

    # Extend the audited digest with per-trial diagnostic counts.
    A['montecarlo']['current_cbf_fail_trials'] = int(np.sum(MC['current_cbf_failed'] > 0))
    A['montecarlo']['poststep_union_trials'] = int(np.sum(MC['poststep_failed'] > 0))
    A['montecarlo']['rejected_trials'] = int(np.sum(MC['qp_rejected'] > 0))
    A['montecarlo']['deadline_pass'] = int(np.sum(MC['deadline_pass']))
    A['montecarlo']['paused_overlap_trials'] = int(np.sum(MC['sat_morph_paused_overlap'] > 0))
    A['montecarlo']['moving_overlap_trials'] = int(np.sum(MC['sat_morph_moving_overlap'] > 0))
    for nm in ('u_max', 'd1', 'burst_dur', 'burst_t0', 'obs_bias', 'tau_m'):
        rejected = np.zeros(9)
        nonpositive = np.zeros(9)
        for j in range(1, 10):
            m = load_result(_res('r2_sensitivity_%s_%02d' % (nm, j)))['S']['metrics']
            rejected[j - 1] = m['qp_rejected_cycles']
            nonpositive[j - 1] = m['qp_nonpositive_exit_cycles']
        A['sensitivity'][nm]['rejected_cycles'] = rejected
        A['sensitivity'][nm]['nonpositive_status_cycles'] = nonpositive

    def _jsonable(v):
        if isinstance(v, dict):
            return {k: _jsonable(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_jsonable(x) for x in v]
        if isinstance(v, np.ndarray):
            return [_jsonable(x) for x in v.tolist()]
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating, float)):
            fv = float(v)
            if math.isnan(fv):
                return None
            if math.isinf(fv):
                return 'Infinity' if fv > 0 else '-Infinity'
            return fv
        return v

    with open(_tr('paper_audit.json'), 'w', encoding='utf-8') as fid:
        json.dump(_jsonable(A), fid, indent=1, ensure_ascii=False)
    from evidence_io import save_result
    save_result(_tr('campaign_evidence_audit'), A=A)
    print('=== AUDITED SCHEDULER ===')
    print(A['scheduler'])
    print('=== AUDITED IMPOSED HOLDS ===')
    for d in (1, 3, 8):
        q = A['timeout']['n%d' % d]
        raw = load_result(_res('r2_overrun_%d' % d))['S']
        print('hold=%d rejected=%d poststep_union=%d poststep_residual_only=%d '
              'nonpositive=%d env_exit=%d max_res=%g'
              % (d, q['uncertified'], q['poststep_failed'],
                 raw['metrics']['poststep_residual_failed_cycles'],
                 raw['metrics']['qp_nonpositive_exit_cycles'],
                 raw['envelope_exit'], q['max_env_delta']))
    print('=== AUDITED TIMING ===')
    print(A['timing'])
    print('=== AUDITED MONTE CARLO ===')
    print(A['montecarlo'])
    print('MC: settled=%d current_CBF_fail_trials=%d poststep_union_trials=%d '
          'rejected_trials=%d deadline_pass=%d paused_overlap=%d moving_overlap=%d'
          % (int(np.sum(MC['actuator_settled'])),
             A['montecarlo']['current_cbf_fail_trials'],
             A['montecarlo']['poststep_union_trials'],
             A['montecarlo']['rejected_trials'],
             A['montecarlo']['deadline_pass'],
             A['montecarlo']['paused_overlap_trials'],
             A['montecarlo']['moving_overlap_trials']))
    print('PAPER_AUDIT_JSON_SAVED')


def main():
    ensure_dirs()
    os.chdir(ROOT_DIR)
    stage = _env('WB_CAMPAIGN_STAGE') or 'regression'
    sweep = _env('WB_SENSITIVITY_NAME')
    amp = _env('WB_SCHEDULER_AMPLITUDE')
    first = _env('WB_MC_FIRST')
    last = _env('WB_MC_LAST')
    if stage not in VALID_STAGES:
        raise AssertionError('Unsupported WB_CAMPAIGN_STAGE: %s' % stage)
    if stage in ('gating_member', 'sensitivity_member') and sweep not in VALID_SWEEPS:
        raise AssertionError('A valid gating/sensitivity member name is required.')
    if stage == 'scheduler' and amp not in ('0.5', '0.8', '1', '1.0', '1.11'):
        raise AssertionError('Scheduler amplitude must be one of 0.5, 0.8, 1.0, 1.11.')
    if stage == 'mc_chunk':
        lo, hi = int(first), int(last)
        if not (1 <= lo <= hi <= 200):
            raise AssertionError('MC chunk bounds must be integer trial indices within 1--200.')

    if stage == 'regression':
        from run_r2_campaign import run_r2_campaign
        run_r2_campaign(['nominal', 'export'], False)
        T = load_result(_res('r2_numerical_regression'))['T']
        for k, v in T.items():
            if k != 'source_manifest':
                print('%s: %s' % (k, v))
    elif stage == 'sensitivity':
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('sensitivity')
    elif stage == 'gating_member':
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('gating_member', sweep)
    elif stage == 'gating_merge':
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('gating_merge')
    elif stage == 'sensitivity_member':
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('sensitivity', sweep)
    elif stage == 'sensitivity_merge':
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('sensitivity_merge')
    elif stage == 'scheduler':
        from run_r2_campaign import run_r2_campaign
        run_r2_campaign(['scheduler'], True, float(amp))
    elif stage == 'mc_chunk':
        from run_montecarlo import run_montecarlo
        run_montecarlo(200, 0, [int(first), int(last)])
    elif stage == 'scheduler_merge':
        from run_r2_campaign import run_r2_campaign
        run_r2_campaign(['scheduler_merge'], True)
    elif stage in ('mc_merge', 'mc'):
        from run_r2_campaign import run_r2_campaign
        run_r2_campaign(['mc'], True)
        MC = load_result(_res('r2_montecarlo'))['MC']
        print('MC_MERGED_N=%d SUCCESS=%d CHECKS=%d'
              % (len(MC['success']), int(np.sum(MC['success'])),
                 int(np.sum(MC['checks_passed']))))
    elif stage == 'inspect_chunks':
        inspect_chunks()
    elif stage == 'paper_report':
        paper_report()
    else:
        from run_r2_campaign import run_r2_campaign
        run_r2_campaign([stage], True)

    # Independently recheck the frozen source list before every successful exit.
    C = load_manifest()
    if 'source_unchanged' in C:
        if not C['source_unchanged']:
            raise AssertionError('Frozen campaign manifest is invalid.')
    if current_hashes(C) != C['source_hash']:
        raise AssertionError('Source changed during stable stage.')
    if stage == 'mc_chunk':
        Q = load_result(_res('r2_mc_chunk_%03d_%03d' % (int(first), int(last))))['MC']
        if not (Q['chunk_complete']
                and Q['trial_range'] == [int(first), int(last)]
                and all(Q['failure_reason'][i - 1] != 'not run' for i in Q['chunk_indices'])
                and Q['source_manifest']['source_hash'] == C['source_hash']):
            raise AssertionError('The saved MC chunk is incomplete or not same-source.')
    print('STABLE_STAGE_SOURCE_RECHECK_PASS')


if __name__ == '__main__':
    main()