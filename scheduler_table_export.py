"""Convert validated scheduler scalar records (scheduler_table_export.m).

rows: list of 32 records, each a 22-element list/tuple. Included in the
19-file source manifest.
"""
import os

import numpy as np

from evidence_io import (ROOT_DIR, RESULT_DIR, TRACE_DIR, ensure_dirs,
                         save_result, write_trace_csv)

SCHEDULER_NAMES = [
    'amplitude', 'frequency', 'scheduler', 'roll_rmse_ss_deg',
    'burst_peak_deg', 'T_morph_s', 'env_violation', 'qp_failed_cycles',
    'sat_morph_s', 'rate_TV', 'margin_TV', 'low_margin_frac',
    'empirical_success', 'envelope_checks', 'envelope_certified',
    'qp_rejected', 'qp_nonpositive_exit', 'host_deadline_exceeded',
    'current_cbf_failed', 'poststep_failed', 'dist_box_failed',
    'poststep_dist_box_failed',
]


def scheduler_table_export(rows):
    ensure_dirs()
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise AssertionError('Scheduler input must be a nonempty record list.')
    for k, rec in enumerate(rows):
        if len(rec) != 22:
            raise AssertionError('Scheduler record %d is not 22 columns.' % (k + 1))
        for cell in rec:
            if not (np.isscalar(cell) or isinstance(cell, (str, bool, np.bool_))):
                raise AssertionError('Scheduler record %d has a nonscalar cell.' % (k + 1))
    if len(rows) != 32:
        raise AssertionError('Scheduler export must contain exactly 32 rows.')
    columns = []
    for j, name in enumerate(SCHEDULER_NAMES):
        col = [rec[j] for rec in rows]
        if name == 'scheduler':
            columns.append((name, col))
        else:
            columns.append((name, np.array(col, dtype=object)))
    write_trace_csv(os.path.join(TRACE_DIR, 'scheduler_stress.csv'), columns)
    table = {name: [rec[j] for rec in rows]
             for j, name in enumerate(SCHEDULER_NAMES)}
    SC = {
        'status': 'merged from 32 raw same-source scheduler trajectories',
        'rows': [list(rec) for rec in rows],
        'table': table,
    }
    save_result(os.path.join(RESULT_DIR, 'r2_scheduler_stress'), SC=SC)
    print('SCHEDULER_TABLE_EXPORT_PASS')
    return SC