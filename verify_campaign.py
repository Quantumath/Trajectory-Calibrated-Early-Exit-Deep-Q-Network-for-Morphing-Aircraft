"""Post-campaign verification utility (host tool, NOT in the 19-file manifest).

Checks exit markers, manifest binding, file counts, and prints the key
audited scalars. Run after formal_campaign_runner.py completes.
"""
import json
import os
import sys

import numpy as np

from evidence_io import (ROOT_DIR, RESULT_DIR, TRACE_DIR, FIG_DIR, MC_RAW_DIR,
                         load_result, load_manifest, current_hashes)


def main():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(('PASS ' if cond else 'FAIL ') + msg)
        if not cond:
            ok = False

    # 1. runner status
    status_file = os.path.join(TRACE_DIR, 'formal_campaign_status.json')
    if os.path.isfile(status_file):
        status = json.load(open(status_file, encoding='utf-8'))
        check(status['state'] == 'completed', 'runner state=%s' % status['state'])
    results_file = os.path.join(TRACE_DIR, 'formal_campaign_results.json')
    if os.path.isfile(results_file):
        results = json.load(open(results_file, encoding='utf-8'))
        failed = [r['stage'] for r in results if not r['passed']]
        check(not failed, 'all %d stages passed (failed: %s)' % (len(results), failed))

    # 2. manifest integrity
    C = load_manifest()
    check(C['source_unchanged'], 'manifest source_unchanged')
    check(current_hashes(C) == C['source_hash'], 'current hashes match frozen manifest')

    # 3. audit markers in logs
    for logname, marker in (
            ('formal_audit.log', 'CAMPAIGN_EVIDENCE_AUDIT_PASS'),
            ('formal_mc_merge.log', 'MONTECARLO_CHUNKS_MERGE_PASS'),
            ('formal_paper_report.log', 'PAPER_AUDIT_JSON_SAVED')):
        p = os.path.join(TRACE_DIR, logname)
        text = open(p, encoding='utf-8', errors='replace').read() if os.path.isfile(p) else ''
        check(marker in text, '%s contains %s' % (logname, marker))

    # 4. MC raw retention
    raws = [f for f in os.listdir(MC_RAW_DIR) if f.startswith('r2_mc_trial_')]
    check(len(raws) == 200, '200 raw MC trajectories retained (%d)' % len(raws))

    # 5. figures
    figs = ['fig1_architecture.pdf', 'fig2_decision.pdf', 'fig3_filter.pdf',
            'fig4_montecarlo.pdf', 'fig5_scheduler_grid.pdf',
            'fig6_sensitivity.pdf', 'fig7_gate_ablation.pdf',
            'fig8_tracking_envelope.pdf']
    for fg in figs:
        p = os.path.join(FIG_DIR, fg)
        check(os.path.isfile(p) and os.path.getsize(p) > 1000, 'figure %s' % fg)

    # 6. audited scalars
    A = load_result(os.path.join(TRACE_DIR, 'campaign_evidence_audit'))['A']
    MC = A['montecarlo']
    print('\n=== AUDITED KEY SCALARS ===')
    print('nominal:', {k: A['nominal'][k] for k in
                       ('T_morph', 'T_settled', 'burst_peak', 'delta_max',
                        'rejected', 'nonpositive', 'success', 'checks')})
    print('nominal rmse_ss:', A['nominal']['rmse_ss'])
    print('stress:', {k: A['stress'][k] for k in
                      ('T_morph', 'T_settled', 'sat_morph', 'sat_moving',
                       'sat_paused', 'delta_max', 'rejected', 'success', 'checks')})
    print('stress rmse_ss:', A['stress']['rmse_ss'])
    print('MC: N=%d successes=%d checks=%d exits=%d certified=%d settled=%d'
          % (MC['N'], MC['successes'], MC['checks'], MC['envelope_exits'],
             MC['certified'], MC['settled']))
    print('MC rmse mean:', MC['rmse_mean'], 'std:', MC['rmse_std'])
    print('MC rmse_ss mean:', MC['rmse_ss_mean'], 'std:', MC['rmse_ss_std'])
    print('MC T_morph mean/max:', MC['T_morph_mean'], MC['T_morph_max'])
    print('scheduler:', A['scheduler'])
    print('timing:', {k: A['timing'][k] for k in ('mean', 'p95', 'p99', 'max', 'n')})
    check(MC['certified'] == 0, 'no trial claims a strict safety certificate')
    check(A['nominal']['success'] and A['stress']['success'],
          'nominal and stress empirically successful')
    print('\nVERIFY_CAMPAIGN_%s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())