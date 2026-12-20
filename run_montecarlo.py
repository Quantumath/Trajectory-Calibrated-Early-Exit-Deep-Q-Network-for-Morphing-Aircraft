"""Monte Carlo robustness campaign (port of run_montecarlo.m).

The random stream is NumPy PCG64 with seed 2026 (documented difference:
MATLAB rng(2026) uses Mersenne Twister, so individual draws differ, but
the sampling protocol, ranges, draw order and replay verification are
identical). trial_range=[first,last] runs a chunk of the SAME fixed
stream; 'merge' validates and concatenates all saved chunks.
fault_trial injects an invalid Euler actuator configuration solely to
regression-test failure retention; never used for production data.
"""
import math
import os

import numpy as np

from dec_params import dec_params, copy_params
from run_decision_sim import run_decision_sim
from evidence_io import (RESULT_DIR, MC_RAW_DIR, ensure_dirs, save_result,
                         load_result, load_manifest, timestamp,
                         nan_safe_equal)


def _res(name):
    return os.path.join(RESULT_DIR, name)


def _draws(n):
    """One continuous fixed stream; draws[j] is the (j+1)-th uniform."""
    return np.random.Generator(np.random.PCG64(2026)).random(5 * n)


def sampled_trial_parameters(P0, i, draws=None):
    """Deterministic replay of the i-th (1-based) sample."""
    if draws is None:
        draws = _draws(i)
    j = 5 * i
    P = copy_params(P0)
    P['inertia_scale'] = 0.8 + 0.5 * draws[j - 5]
    bscale = 0.7 + 0.6 * draws[j - 4]
    P['bursts'] = P0['bursts'].copy()
    P['bursts'][:, 2:5] = P0['bursts'][:, 2:5] * bscale
    P['S0x_base'] = P0['S0x_base'] * (0.7 + 0.6 * draws[j - 3])
    P['u_max'] = P0['u_max'] * (0.85 + 0.15 * draws[j - 2])
    P['d1'] = P0['d1'] * (0.7 + 0.6 * draws[j - 1])
    return P


def _error_record(P, msg):
    S = {
        'run_error': msg, 'parameters': P, 'n_completed': 0,
        't': np.zeros((0, 1)), 'envelope_exit': True,
        'failed_time': math.nan, 'failure_reason': msg,
    }
    S['metrics'] = {
        'rmse': np.full(3, math.nan), 'T_morph': math.nan,
        'T_settled': math.nan, 'morphing_completed': False,
        'actuator_settled': False, 'env_violation': math.nan,
        'sat_dwell': math.nan, 'delta_max': math.nan,
        'rmse_ss': np.full(3, math.nan), 'qp_time_p99_ms': math.nan,
        'qp_failed_cycles': math.nan, 'qp_timeout_cycles': math.nan,
        'poststep_failed_cycles': math.nan, 'envelope_certified': False,
        'qp_rejected_cycles': math.nan, 'dist_box_violation_cycles': math.nan,
        'poststep_dist_box_violation_cycles': math.nan,
        'envelope_checks_passed': False, 'deadline_compliant': False,
        'empirical_success': False, 'envelope_exit': True,
        'current_cbf_failed_cycles': math.nan,
        'qp_nonpositive_exit_cycles': math.nan,
        'qp_deadline_exceeded_cycles': math.nan,
        'sat_morph_overlap': math.nan, 'sat_morph_moving_overlap': math.nan,
        'sat_morph_paused_overlap': math.nan,
    }
    return S


def run_montecarlo(N=200, fault_trial=0, trial_range=None, output_dir=''):
    ensure_dirs()
    result_dir = output_dir if output_dir else RESULT_DIR
    if isinstance(trial_range, str) and trial_range == 'merge':
        return merge_chunks(N, output_dir)
    P0 = dec_params()
    if N < 1 or N != int(N) or fault_trial < 0 or fault_trial != int(fault_trial):
        raise ValueError('N and fault_trial must be nonnegative integers, with N positive.')
    if trial_range is None:
        trial_range = [1, N]
    trial_range = [int(trial_range[0]), int(trial_range[1])]
    if not (1 <= trial_range[0] <= trial_range[1] <= N):
        raise ValueError('Invalid Monte Carlo trial range.')
    manifest = load_manifest()
    MC = {
        'base_parameters': P0, 'run_timestamp': timestamp(),
        'rmse': np.full((N, 3), math.nan), 'T_morph': np.full(N, math.nan),
        'T_settled': np.full(N, math.nan),
        'morphing_completed': np.zeros(N, bool),
        'actuator_settled': np.zeros(N, bool),
        'env_viol': np.full(N, math.nan), 'sat_dwell': np.full(N, math.nan),
        'success': np.zeros(N, bool), 'pert': np.zeros((N, 5)),
        'delta_max': np.full(N, math.nan), 'rmse_ss': np.full((N, 3), math.nan),
        'qp_p99': np.full(N, math.nan), 'qp_failed': np.full(N, math.nan),
        'qp_timeout': np.full(N, math.nan), 'poststep_failed': np.full(N, math.nan),
        'envelope_violation_count': np.full(N, math.nan),
        'certified': np.zeros(N, bool), 'checks_passed': np.zeros(N, bool),
        'empirical_success': np.zeros(N, bool), 'envelope_exit': np.zeros(N, bool),
        'current_cbf_failed': np.full(N, math.nan),
        'qp_nonpositive_exit': np.full(N, math.nan),
        'qp_deadline_exceeded': np.full(N, math.nan),
        'deadline_pass': np.zeros(N, bool), 'theory_bound': np.full(N, math.nan),
        'qp_rejected': np.full(N, math.nan), 'dist_box_failed': np.full(N, math.nan),
        'poststep_dist_box_failed': np.full(N, math.nan),
        'sat_morph_overlap': np.full(N, math.nan),
        'sat_morph_moving_overlap': np.full(N, math.nan),
        'sat_morph_paused_overlap': np.full(N, math.nan),
        'failure_reason': ['not run'] * N, 'failed_time': np.full(N, math.nan),
        'trial_parameters': [None] * N, 'trial_run_timestamp': [''] * N,
        'raw_trial_files': [''] * N,
        'campaign_kind': 'production' if fault_trial == 0 else 'fault-injection smoke test',
        'source_manifest': manifest, 'seed': 2026,
        'rng_algorithm': 'numpy PCG64',
        'trial_range': trial_range, 'chunk_complete': False,
        'chunk_indices': list(range(trial_range[0], trial_range[1] + 1)),
        'sampling': {'inertia': [0.8, 1.3], 'burst': [0.7, 1.3],
                     'mass_center': [0.7, 1.3], 'actuator': [0.85, 1.0],
                     'morphing_slope': [0.7, 1.3]},
    }
    draws = _draws(N)
    print('Monte Carlo: %d trials; current range %d--%d'
          % (N, trial_range[0], trial_range[1]))
    for i in range(1, N + 1):
        P = sampled_trial_parameters(P0, i, draws)
        MC['pert'][i - 1, :] = [
            P['inertia_scale'], 0.7 + 0.6 * draws[5 * i - 4],
            P['S0x_base'] / P0['S0x_base'], P['u_max'] / P0['u_max'],
            P['d1'] / P0['d1']]
        MC['trial_parameters'][i - 1] = P
        if i < trial_range[0] or i > trial_range[1]:
            continue
        MC['failure_reason'][i - 1] = 'not completed'
        if i == fault_trial:
            P['tau_m'] = P['step'] / 2
        MC['trial_run_timestamp'][i - 1] = timestamp()
        Psample = copy_params(P)
        print('MC_TRIAL_BEGIN %d' % i)
        try:
            S = run_decision_sim(P)
        except Exception as exc:  # retained as an unsuccessful trial
            S = _error_record(P, str(exc))
        if S['envelope_exit'] != S['metrics']['envelope_exit']:
            raise AssertionError('MC trial %d has inconsistent envelope-exit fields.' % i)
        m = S['metrics']
        MC['rmse'][i - 1, :] = m['rmse']
        MC['T_morph'][i - 1] = m['T_morph']
        MC['T_settled'][i - 1] = m['T_settled']
        MC['morphing_completed'][i - 1] = m['morphing_completed']
        MC['actuator_settled'][i - 1] = m['actuator_settled']
        MC['env_viol'][i - 1] = m['env_violation']
        MC['envelope_exit'][i - 1] = m['envelope_exit']
        MC['sat_dwell'][i - 1] = m['sat_dwell']
        MC['success'][i - 1] = m['empirical_success']
        MC['delta_max'][i - 1] = m['delta_max']
        MC['rmse_ss'][i - 1, :] = m['rmse_ss']
        MC['qp_p99'][i - 1] = m['qp_time_p99_ms']
        MC['qp_failed'][i - 1] = m['qp_failed_cycles']
        MC['qp_timeout'][i - 1] = m['qp_timeout_cycles']
        MC['qp_nonpositive_exit'][i - 1] = m['qp_nonpositive_exit_cycles']
        MC['qp_deadline_exceeded'][i - 1] = m['qp_deadline_exceeded_cycles']
        MC['current_cbf_failed'][i - 1] = m['current_cbf_failed_cycles']
        MC['poststep_failed'][i - 1] = m['poststep_failed_cycles']
        if 'x' in S and isinstance(S['x'], np.ndarray) and S['x'].shape[1] == 6 \
                and S['x'].shape[0] > 0:
            MC['envelope_violation_count'][i - 1] = int(np.sum(np.any(
                np.abs(S['x'][:, 0:3] - S['cmd']) > S['lam'], axis=1)))
        else:
            MC['envelope_violation_count'][i - 1] = math.nan
        MC['certified'][i - 1] = m['envelope_certified']
        MC['checks_passed'][i - 1] = m['envelope_checks_passed']
        MC['empirical_success'][i - 1] = m['empirical_success']
        MC['deadline_pass'][i - 1] = bool(m['deadline_compliant'])
        MC['qp_rejected'][i - 1] = m['qp_rejected_cycles']
        MC['dist_box_failed'][i - 1] = m['dist_box_violation_cycles']
        MC['poststep_dist_box_failed'][i - 1] = m['poststep_dist_box_violation_cycles']
        MC['sat_morph_overlap'][i - 1] = m['sat_morph_overlap']
        MC['sat_morph_moving_overlap'][i - 1] = m['sat_morph_moving_overlap']
        MC['sat_morph_paused_overlap'][i - 1] = m['sat_morph_paused_overlap']
        if m['envelope_exit']:
            MC['success'][i - 1] = False
            MC['failure_reason'][i - 1] = S['failure_reason']
            MC['failed_time'][i - 1] = S.get('failed_time', math.nan)
        elif 'run_error' in S:
            MC['success'][i - 1] = False
            MC['failure_reason'][i - 1] = S['run_error']
        elif not m['envelope_checks_passed']:
            MC['failure_reason'][i - 1] = 'Completed trajectory failed numerical acceptance checks.'
        elif not m['empirical_success']:
            MC['failure_reason'][i - 1] = 'Morphing target was not reached and physically settled by T_end.'
        else:
            MC['failure_reason'][i - 1] = ''
        MC['theory_bound'][i - 1] = math.nan
        if fault_trial == 0:
            os.makedirs(MC_RAW_DIR, exist_ok=True)
            raw_file = os.path.join(MC_RAW_DIR, 'r2_mc_trial_%03d' % i)
            S['source_manifest'] = MC['source_manifest']
            save_result(raw_file, S=S, Psample=Psample)
            MC['raw_trial_files'][i - 1] = raw_file + '.npz'
        print('MC_TRIAL_SAVED %d' % i)
    MC['chunk_complete'] = True
    if fault_trial != 0:
        save_result(_res('r2_montecarlo_fault_smoke'), MC=MC)
    elif trial_range == [1, N]:
        save_result(_res('r2_montecarlo'), MC=MC)
    else:
        save_result(_res('r2_mc_chunk_%03d_%03d' % (trial_range[0], trial_range[1])), MC=MC)
    idx = slice(trial_range[0] - 1, trial_range[1])
    succ = MC['success'][idx]
    print('CHUNK SUCCESS RATE: %.1f%% (%d/%d)'
          % (100 * float(np.mean(succ)), int(np.sum(succ)), succ.size))
    rm = MC['rmse'][idx]
    print('CHUNK RMSE mean+-std (deg): ' + '  '.join(
        '%.4f+-%.4f' % (np.nanmean(rm[:, j]), np.nanstd(rm[:, j], ddof=1))
        for j in range(3)))
    ok = np.flatnonzero(succ)
    if ok.size:
        tm = MC['T_morph'][idx][ok]
        print('T_morph (successful): mean %.3f s, max %.3f s'
              % (float(np.mean(tm)), float(np.max(tm))))
    else:
        print('No successful Monte Carlo trials; completion statistics are not reported.')
    print('chunk env_viol: max %.5f, sat_dwell mean %.4f'
          % (float(np.nanmax(MC['env_viol'][idx])),
             float(np.nanmean(MC['sat_dwell'][idx]))))
    return MC


def merge_chunks(N, output_dir=''):
    result_dir = output_dir if output_dir else RESULT_DIR
    manifest = load_manifest()
    MC = {}
    assigned = np.zeros(N, bool)
    complete = np.zeros(N, bool)
    count = 0
    names = None
    metadata_names = {'base_parameters', 'seed', 'sampling', 'campaign_kind',
                      'rng_algorithm'}
    draws = _draws(N)
    for first in range(1, N + 1, 20):
        last = min(N, first + 19)
        L = load_result(os.path.join(result_dir, 'r2_mc_chunk_%03d_%03d' % (first, last)))
        Q = L['MC']
        idx = list(range(first, last + 1))
        if not (Q['chunk_complete'] and Q['trial_range'] == [first, last]
                and Q['chunk_indices'] == idx and Q['seed'] == 2026
                and Q['campaign_kind'] == 'production'
                and Q['source_manifest']['source_hash'] == manifest['source_hash']
                and Q['source_manifest']['source_files'] == manifest['source_files']):
            raise AssertionError('Invalid or stale MC chunk %d--%d.' % (first, last))
        if not nan_safe_equal(Q['base_parameters'], manifest['parameters']):
            raise AssertionError('MC chunk %d--%d has inconsistent base parameters.' % (first, last))
        if names is None:
            names = [k for k in Q.keys()
                     if k not in ('trial_range', 'chunk_indices', 'chunk_complete')]
        else:
            if set(Q.keys()) - {'trial_range', 'chunk_indices', 'chunk_complete'} != set(names):
                raise AssertionError('MC chunk %d--%d has a different field schema.' % (first, last))
        for i in idx:
            if assigned[i - 1]:
                raise AssertionError('Duplicate MC trial %d.' % i)
            assigned[i - 1] = True
            if not nan_safe_equal(Q['trial_parameters'][i - 1],
                                  sampled_trial_parameters(Q['base_parameters'], i, draws)):
                raise AssertionError('MC chunk %d--%d has inconsistent sampled parameters at trial %d.'
                                     % (first, last, i))
            if not MC:
                for name in names:
                    MC[name] = Q[name]
                MC['trial_range'] = [1, N]
                MC['chunk_indices'] = list(range(1, N + 1))
                MC['chunk_complete'] = True
                MC['chunk_count'] = math.ceil(N / 20)
                MC['source_manifest'] = manifest
                MC['merge_timestamp'] = timestamp()
            for name in names:
                if name in metadata_names:
                    if not nan_safe_equal(MC[name], Q[name]):
                        raise AssertionError('MC metadata differs at chunk %d--%d: %s.'
                                             % (first, last, name))
                    continue
                if name in ('source_manifest', 'run_timestamp'):
                    continue
                value = Q[name]
                if isinstance(value, np.ndarray) and value.shape[0] == N:
                    MC[name][i - 1] = value[i - 1]
                elif isinstance(value, list) and len(value) == N:
                    MC[name][i - 1] = value[i - 1]
                else:
                    raise AssertionError('Unsupported MC field layout in chunk %d--%d: %s.'
                                         % (first, last, name))
            complete[i - 1] = Q['failure_reason'][i - 1] != 'not run'
            if not Q['trial_run_timestamp'][i - 1]:
                raise AssertionError('MC trial %d has no execution timestamp.' % i)
            raw = Q['raw_trial_files'][i - 1]
            if not raw or not os.path.isfile(raw):
                raise AssertionError('MC trial %d has no retained raw trajectory.' % i)
        count += len(idx)
    if not (count == N and assigned.all() and complete.all()
            and MC['chunk_count'] == math.ceil(N / 20)):
        raise AssertionError('The Monte Carlo aggregate has missing or incomplete trials.')
    if not np.array_equal(MC['success'], MC['empirical_success']):
        raise AssertionError('MC success fields differ.')
    for i in range(N):
        if MC['success'][i] and MC['failure_reason'][i] != '':
            raise AssertionError('MC success and failure-reason fields are inconsistent.')
        if MC['success'][i]:
            if not (math.isfinite(MC['T_morph'][i]) and math.isfinite(MC['T_settled'][i])
                    and MC['checks_passed'][i]):
                raise AssertionError('A successful MC trial lacks finite completion or numerical acceptance.')
    save_result(os.path.join(result_dir, 'r2_montecarlo'), MC=MC)
    print('MONTECARLO_CHUNKS_MERGE_PASS')
    return MC