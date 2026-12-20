"""Second-round campaign (port of run_r2_campaign.m).

Stages: nominal, baselines, battery, gating, sensitivity, mc, scheduler,
scheduler_merge, timeout, actuator, export, audit. 'export' writes
traces; 'audit' validates every completed stage and only then
regenerates the digest and paper figures.
"""
import math
import os
import sys

import numpy as np

from dec_params import dec_params, copy_params
from run_decision_sim import run_decision_sim
from evidence_io import (ROOT_DIR, RESULT_DIR, TRACE_DIR, ensure_dirs,
                         save_result, load_result, build_manifest,
                         save_manifest, load_manifest, current_hashes,
                         assert_manifest_entry, finalize_manifest,
                         write_trace_csv, nan_safe_equal, timestamp)
from scheduler_table_export import scheduler_table_export


def _res(name):
    return os.path.join(RESULT_DIR, name)


def _tr(name):
    return os.path.join(TRACE_DIR, name)


TRACE_COLUMNS = [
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


def export_cycle_trace(matfile, out):
    L = load_result(matfile)
    S = L['S'] if 'S' in L else L['Se']
    n = S['n_completed']
    failure_reason = [''] * n
    failure_time = np.full(n, math.nan)
    if S['envelope_exit'] and n > 0:
        failure_reason[-1] = S['failure_reason']
        failure_time[-1] = S['failed_time']
    columns = [(name, S[key]) for name, key in TRACE_COLUMNS]
    columns.append(('failure_reason', failure_reason))
    columns.append(('failed_time_s', failure_time))
    write_trace_csv(out, columns)


MC_TRACE_FIELDS = [
    ('trial', None), ('perturbation', 'pert'), ('rmse_deg', 'rmse'),
    ('rmse_ss_deg', 'rmse_ss'), ('T_morph_s', 'T_morph'),
    ('env_violation', 'env_viol'), ('qp_p99_ms', 'qp_p99'),
    ('delta_s_max', 'delta_max'), ('T_settled_s', 'T_settled'),
    ('morphing_completed', 'morphing_completed'),
    ('actuator_settled', 'actuator_settled'), ('envelope_exit', 'envelope_exit'),
    ('qp_failed_cycles', 'qp_failed'), ('qp_timeout_cycles', 'qp_timeout'),
    ('qp_nonpositive_exit_cycles', 'qp_nonpositive_exit'),
    ('host_deadline_exceeded_cycles', 'qp_deadline_exceeded'),
    ('current_cbf_fail_cycles', 'current_cbf_failed'),
    ('poststep_failed_cycles', 'poststep_failed'),
    ('certificate_pass', 'certified'), ('qp_rejected_cycles', 'qp_rejected'),
    ('dist_box_failed_cycles', 'dist_box_failed'),
    ('poststep_dist_box_failed_cycles', 'poststep_dist_box_failed'),
    ('host_deadline_compliant', 'deadline_pass'),
    ('envelope_checks_passed', 'checks_passed'),
    ('empirical_success', 'empirical_success'),
    ('trial_run_timestamp', 'trial_run_timestamp'),
    ('failure_reason', 'failure_reason'), ('failed_time_s', 'failed_time'),
    ('sat_morph_overlap_s', 'sat_morph_overlap'),
    ('sat_morph_moving_overlap_s', 'sat_morph_moving_overlap'),
    ('sat_morph_paused_overlap_s', 'sat_morph_paused_overlap'),
]


def write_mc_trace(MC, out):
    N = len(MC['success'])
    columns = []
    for name, key in MC_TRACE_FIELDS:
        if key is None:
            columns.append((name, np.arange(1, N + 1, dtype=float).reshape(N, 1)))
        else:
            columns.append((name, MC[key]))
    write_trace_csv(out, columns)


def _sched_row(a, f, mode, S):
    q = S['metrics']
    return [a, f, mode, q['rmse_ss'][0], q['burst_peak'], q['T_morph'],
            q['env_violation'], q['qp_failed_cycles'], q['sat_morph_overlap'],
            float(np.sum(np.abs(np.diff(S['v'][:, 0])))),
            float(np.sum(np.abs(np.diff(S['margin'][:, 0])))),
            float(np.mean(np.abs(S['margin'][:, 0]) < S['parameters']['m0'])),
            q['empirical_success'], q['envelope_checks_passed'],
            q['envelope_certified'], q['qp_rejected_cycles'],
            q['qp_nonpositive_exit_cycles'], q['qp_deadline_exceeded_cycles'],
            q['current_cbf_failed_cycles'], q['poststep_failed_cycles'],
            q['dist_box_violation_cycles'], q['poststep_dist_box_violation_cycles']]


def summarize_results(stages, scheduler_amplitude=None):
    D = {'run_timestamp': timestamp(),
         'status': 'completed same-source campaign; conditional numerical evidence'}

    def load_metric(name):
        return load_result(_res(name))['S']['metrics']

    if 'nominal' in stages or 'export' in stages:
        D['nominal'] = load_metric('r2_nominal')
        D['stress'] = load_metric('r2_stress')
    if 'battery' in stages and 'sensitivity' not in stages:
        D['comparison'] = load_result(_res('r2_summary'))['R']
        D['gating'] = load_result(_res('r2_gate_summary'))['G']
        D['sensitivity'] = load_result(_res('r2_sensitivity'))['Sv']
        D['burstgap'] = load_result(_res('r2_burstgap'))['B']
        D['morphmodel'] = load_result(_res('r2_morphmodel'))['M']
        D['timing'] = load_result(_res('r2_timing'))['T']
    if 'scheduler' in stages and scheduler_amplitude is None:
        Q = load_result(_res('r2_scheduler_stress'))['SC']['table']
        D['scheduler'] = Q
        margin = np.array([s == 'margin' for s in Q['scheduler']])
        rg = np.array([s == 'rg' for s in Q['scheduler']])
        succ = np.array(Q['empirical_success'], dtype=bool)
        chk = np.array(Q['envelope_checks'], dtype=bool)
        cert = np.array(Q['envelope_certified'], dtype=bool)
        D['scheduler_counts'] = {
            'rows': len(Q['amplitude']), 'width': 22,
            'margin_empirical': int(np.sum(succ & margin)),
            'margin_checks': int(np.sum(chk & margin)),
            'rg_empirical': int(np.sum(succ & rg)),
            'rg_checks': int(np.sum(chk & rg)),
            'certified': int(np.sum(cert)),
        }
    if 'timeout' in stages:
        D['timeout'] = load_result(_res('r2_overrun'))['TO']
    if 'actuator' in stages:
        AM = load_result(_res('r2_actuator'))['AM']
        if not (all(AM['table']['slew_error_deg_s2'] == np.zeros(5))
                and all(AM['table']['actuator_settled'])):
            raise AssertionError('Every finite-slew actuator trajectory must settle and satisfy its slew bound.')
        D['actuator'] = AM['table']
    if 'mc' in stages:
        MC = load_result(_res('r2_montecarlo'))['MC']
        succ = MC['success']
        D['montecarlo'] = {
            'N': len(succ), 'successes': int(np.sum(succ)),
            'checks': int(np.sum(MC['checks_passed'])),
            'envelope_exits': int(np.sum(MC['envelope_exit'])),
            'certified': int(np.sum(MC['certified'])),
            'T_morph_mean': float(np.nanmean(MC['T_morph'][succ])),
            'T_morph_max': float(np.nanmax(MC['T_morph'][succ])),
            'T_settled_max': float(np.nanmax(MC['T_settled'][succ])),
            'rmse_mean': np.nanmean(MC['rmse'], axis=0),
            'rmse_std': np.nanstd(MC['rmse'], axis=0, ddof=1),
            'rmse_ss_mean': np.nanmean(MC['rmse_ss'], axis=0),
            'rmse_ss_std': np.nanstd(MC['rmse_ss'], axis=0, ddof=1),
            'failure_reasons': [MC['failure_reason'][i] for i in range(len(succ)) if not succ[i]],
        }
    if 'audit' in stages:
        A = load_result(_tr('campaign_evidence_audit'))['A']
        D['nominal'] = load_metric('r2_nominal')
        D['stress'] = load_metric('r2_stress')
        D['comparison'] = load_result(_res('r2_summary'))['R']
        D['gating'] = A['gating']
        D['sensitivity'] = A['sensitivity']
        D['burstgap'] = A['burstgap']
        D['morphmodel'] = A['morphmodel']
        D['timing'] = A['timing']
        D['scheduler_counts'] = A['scheduler']
        D['timeout'] = A['timeout']
        D['actuator'] = A['actuator']
        D['montecarlo'] = A['montecarlo']
    return D


def run_r2_campaign(stages, skip_regression=False, scheduler_amplitude=None):
    if isinstance(stages, str):
        stages = [stages]
    valid = {'nominal', 'baselines', 'battery', 'mc', 'scheduler',
             'scheduler_merge', 'timeout', 'actuator', 'export', 'audit',
             'sensitivity', 'gating'}
    if not set(stages) <= valid:
        raise AssertionError('Unknown campaign stage. No zero-run success is permitted.')
    if scheduler_amplitude is not None and \
            not any(abs(scheduler_amplitude - a) < 1e-12 for a in (0.5, 0.8, 1.0, 1.11)):
        raise AssertionError('Scheduler amplitude must be empty or one of 0.5, 0.8, 1.0, 1.11.')
    ensure_dirs()
    P0 = dec_params()
    new_campaign = (not skip_regression) or ('nominal' in stages)
    if new_campaign:
        manifest = build_manifest(stages)
    else:
        manifest = load_manifest()
        if not manifest.get('source_unchanged'):
            raise AssertionError('The reused campaign manifest is incomplete or invalid.')
    if P0['use_adp'] is not False:
        raise AssertionError('The production controller must keep the optional critic disabled.')
    save_manifest(manifest)
    if not skip_regression:
        from test_r2_numerics import test_r2_numerics
        regression = test_r2_numerics()
        if not (regression['nominal_export_valid'] and regression['early_exit_record_valid']):
            raise AssertionError('The regression suite must pass before any campaign stage is run.')

    if 'nominal' in stages:
        S = run_decision_sim(P0)
        S['source_manifest'] = manifest
        save_result(_res('r2_nominal'), S=S, P=P0)
        save_result(os.path.join(ROOT_DIR, 'S_proposed'), S=S, P0=P0)
        Ps = copy_params(P0)
        Ps['bursts'][3, 2:5] = [1.0, 0.85, 0.70]
        Ps['u_max'] = 185.0
        S = run_decision_sim(Ps)
        S['source_manifest'] = manifest
        save_result(_res('r2_stress'), S=S, P=Ps)

    if 'baselines' in stages:
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('baselines')

    if 'battery' in stages:
        from run_revision_experiments import run_revision_experiments
        if 'gating' in stages:
            run_revision_experiments('gating')
        else:
            run_revision_experiments('gating_merge')
        run_revision_experiments(['timing', 'burstgap', 'morphmodel'])

    if 'sensitivity' in stages:
        from run_revision_experiments import run_revision_experiments
        run_revision_experiments('sensitivity')

    if 'mc' in stages:
        from run_montecarlo import run_montecarlo
        MC = run_montecarlo(200, 0, 'merge')
        write_mc_trace(MC, _tr('montecarlo_trials.csv'))

    if 'scheduler_merge' in stages:
        expected_rows = []
        for a in (0.5, 0.8, 1.0, 1.11):
            for f in (0.5, 1, 2, 4):
                for mode in ('margin', 'rg'):
                    raw = load_result(_res('r2_sched_%s_a%d_f%d'
                                           % (mode, round(100 * a), round(10 * f))))
                    assert_manifest_entry(raw['S'], manifest, 'scheduler merge input')
                    expected_rows.append(_sched_row(a, f, mode, raw['S']))
        rows = []
        group_source = []
        for a in (0.5, 0.8, 1.0, 1.11):
            file = _res('r2_scheduler_a%d' % round(100 * a))
            Q = load_result(file)['SC']
            if not (len(Q['rows']) == 8 and len(Q['rows'][0]) == 22
                    and Q['source_manifest']['source_hash'] == manifest['source_hash']
                    and Q['source_manifest']['source_files'] == manifest['source_files']):
                raise AssertionError('Scheduler amplitude group is incomplete or stale: %.2f.' % a)
            rows.extend(Q['rows'])
            group_source.append(file + '.npz')
        if not nan_safe_equal(rows, expected_rows):
            raise AssertionError('Merged scheduler rows differ from the raw same-source trajectories.')
        SC = {'status': 'completed same-source campaign; conditional numerical evidence',
              'rows': rows, 'group_source': group_source}

    if 'scheduler_merge' in stages and 'scheduler' not in stages:
        SC = scheduler_table_export(SC['rows'])
        SC['source_manifest'] = manifest
        save_result(_res('r2_scheduler_stress'), SC=SC)
    elif 'scheduler' in stages:
        amps = [0.5, 0.8, 1.0, 1.11]
        freqs = [0.5, 1, 2, 4]
        SC = {'status': 'completed same-source campaign; conditional numerical evidence',
              'rows': []}
        for a in amps:
            if scheduler_amplitude is not None and a != scheduler_amplitude:
                continue
            for f in freqs:
                P = copy_params(P0)
                P['bursts'][3, 2:5] = P0['bursts'][3, 2:5] * a
                P['dist_freq_scale'] = f
                for mode in ('margin', 'rg'):
                    print('SCHEDULER_BEGIN %.2f %.1f %s' % (a, f, mode))
                    P['sched_mode'] = mode
                    S = run_decision_sim(P)
                    S['source_manifest'] = manifest
                    SC['rows'].append(_sched_row(a, f, mode, S))
                    save_result(_res('r2_sched_%s_a%d_f%d'
                                     % (mode, round(100 * a), round(10 * f))), S=S, P=copy_params(P))
        if scheduler_amplitude is not None:
            SC['source_manifest'] = manifest
            save_result(_res('r2_scheduler_a%d' % round(100 * scheduler_amplitude)), SC=SC)
            print('SCHEDULER_AMPLITUDE_COMPLETE %.2f' % scheduler_amplitude)
        else:
            SC = scheduler_table_export(SC['rows'])
            SC['source_manifest'] = manifest
            save_result(_res('r2_scheduler_stress'), SC=SC)

    if 'timeout' in stages:
        TO = {}
        for d in (1, 3, 8):
            P = copy_params(P0)
            P['force_overrun_cycles'] = d
            P['enforce_deadline'] = False
            S = run_decision_sim(P)
            S['source_manifest'] = manifest
            save_result(_res('r2_overrun_%d' % d), S=S, P=P)
            TO['n%d' % d] = {
                'cycles': d, 'env_viol': S['metrics']['env_violation'],
                'uncertified': S['metrics']['qp_failed_cycles'],
                'max_env_delta': S['metrics']['delta_env_max'],
                'poststep_failed': S['metrics']['poststep_failed_cycles'],
            }
        TO['status'] = 'completed same-source campaign; conditional numerical evidence'
        TO['source_manifest'] = manifest
        save_result(_res('r2_overrun'), TO=TO)

    if 'actuator' in stages:
        AM = {'rows': []}
        for tm in (0.0, 0.075, 0.15, 0.3, 0.6):
            P = copy_params(P0)
            P['tau_m'] = tm
            P['v_rate_max'] = 30.0
            S = run_decision_sim(P)
            S['source_manifest'] = manifest
            m = S['metrics']
            dv = np.concatenate([[S['v'][0, 0]],
                                 S['v'][1:, 0] - S['v_next'][:-1, 0]])
            slew = max(0.0, float(np.max(np.abs(dv))) / P['step'] - P['v_rate_max'] - 1e-9)
            key = 't%d' % round(1000 * tm)
            AM[key] = {
                'tau_m': tm, 'T_morph': m['T_morph'], 'T_settled': m['T_settled'],
                'actuator_settled': m['actuator_settled'],
                'env_viol': m['env_violation'], 'qp_failed': m['qp_failed_cycles'],
                'empirical_success': m['empirical_success'],
                'checks_passed': m['envelope_checks_passed'], 'slew_error': slew,
                'certified': m['envelope_certified'],
                'TV_rate': float(np.sum(np.abs(np.diff(S['v'][:, 0])))),
                'TV_u': float(np.sum(m['TV_u'])),
                'min_margin': float(np.min(S['margin'])),
            }
            AM['rows'].append([tm, m['T_morph'], m['T_settled'],
                               m['actuator_settled'], m['env_violation'],
                               m['qp_failed_cycles'], m['empirical_success'],
                               m['envelope_checks_passed'], m['envelope_certified'],
                               slew, AM[key]['TV_rate'], AM[key]['TV_u'],
                               AM[key]['min_margin']])
            save_result(_res('r2_actuator_%d' % round(1000 * tm)), S=S, P=P)
        names = ['tau_m_s', 'T_morph_s', 'T_settled_s', 'actuator_settled',
                 'env_violation', 'qp_failed_cycles', 'empirical_success',
                 'envelope_checks_passed', 'envelope_certified',
                 'slew_error_deg_s2', 'rate_TV', 'torque_TV_Nm', 'min_margin_Nm']
        AM['table'] = {name: [row[j] for row in AM['rows']]
                       for j, name in enumerate(names)}
        write_trace_csv(_tr('actuator_grid.csv'),
                        [(name, np.array(AM['table'][name], dtype=object))
                         for name in names])
        AM['status'] = 'completed same-source campaign; conditional numerical evidence'
        AM['source_manifest'] = manifest
        save_result(_res('r2_actuator'), AM=AM)

    if 'export' in stages:
        if new_campaign:
            Pe = copy_params(P0)
            Pe['bursts'] = np.array([[0.0, 20.0, 50.0, 50.0, 50.0]])
            Pe['u_max'] = 1.0
            Pe['use_observer'] = False
            Se = run_decision_sim(Pe)
            Se['source_manifest'] = manifest
            save_result(_res('r2_early_exit'), Se=Se, Pe=Pe)
        L = load_result(_res('r2_early_exit'))
        assert_manifest_entry(L['Se'], manifest, 'early exit')
        Se, Pe = L['Se'], L['Pe']
        if not (Se['envelope_exit'] and Se['n_completed'] == len(Se['t'])
                and len(Se['t']) < round(Pe['T_end'] / Pe['step'])):
            raise AssertionError('The early-exit fixture must contain only executed samples.')
        from certcheck_r2 import certcheck_r2
        certcheck_r2(Se, _res('r2_early_exit_certificate'))
        for tag in ('nominal', 'stress'):
            L = load_result(_res('r2_%s' % tag))
            assert_manifest_entry(L['S'], manifest, tag)
        export_cycle_trace(_res('r2_nominal'), _tr('nominal_cycles.csv'))
        export_cycle_trace(_res('r2_stress'), _tr('stress_cycles.csv'))
        export_cycle_trace(_res('r2_early_exit'), _tr('early_exit_cycles.csv'))
        L = load_result(_res('r2_nominal'))
        certcheck_r2(L['S'], _res('r2_certificate'))
        D = summarize_results(stages, scheduler_amplitude)
        save_result(_res('r2_results_digest'), D=D)
        from plot_architecture import plot_architecture
        plot_architecture()

    if 'audit' in stages:
        from export_campaign_evidence import export_campaign_evidence
        A = export_campaign_evidence(ROOT_DIR)
        D = summarize_results(['audit'], scheduler_amplitude)
        D['audit'] = A
        save_result(_res('r2_results_digest'), D=D)
        from plot_architecture import plot_architecture
        from plot_paper_figs import plot_paper_figs
        plot_architecture()
        plot_paper_figs()

    finalize_manifest(manifest)
    print('R2 campaign stage(s) complete')


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args:
        raise SystemExit('An explicit campaign stage list is required.')
    stages = args[0].split(',')
    skip = len(args) > 1 and args[1] == 'skip_regression'
    amp = float(args[2]) if len(args) > 2 else None
    run_r2_campaign(stages, skip, amp)