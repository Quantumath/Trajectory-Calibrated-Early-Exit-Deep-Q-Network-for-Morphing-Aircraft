"""Shared evidence-chain helpers: result IO, SHA-256 manifest, CSV export.

Result files are .npz (MATLAB .mat equivalent): each top-level variable
is stored as a pickled object array so nested dicts/arrays round-trip.
The 19-file source manifest mirrors decision_sim/run_r2_campaign.m.
"""
import hashlib
import math
import os
from datetime import datetime

import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(ROOT_DIR, 'results')
TRACE_DIR = os.path.join(ROOT_DIR, 'traceability')
FIG_DIR = os.path.join(ROOT_DIR, 'figures')
MC_RAW_DIR = os.path.join(ROOT_DIR, 'mc_raw')

# Python counterparts of the frozen 19-file MATLAB source manifest.
SOURCE_FILES = [
    'run_r2_campaign.py', 'run_decision_sim.py', 'dec_params.py',
    'ptfdo_step.py', 'cbf_qp_filter.py', 'cbf_residual_eval.py',
    'run_montecarlo.py', 'run_revision_experiments.py', 'certcheck_r2.py',
    'model_dynamic_dec.py', 'scheduler_step.py', 'scheduler_rg.py',
    'critic_step.py', 'qp_last_iterate_accept.py', 'test_r2_numerics.py',
    'plot_paper_figs.py', 'plot_architecture.py',
    'export_campaign_evidence.py', 'scheduler_table_export.py',
]


def ensure_dirs():
    for d in (RESULT_DIR, TRACE_DIR, FIG_DIR, MC_RAW_DIR):
        os.makedirs(d, exist_ok=True)


def timestamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def save_result(path, **variables):
    """MATLAB save() equivalent: pickled object arrays per variable."""
    data = {}
    for k, v in variables.items():
        arr = np.empty(1, dtype=object)
        arr[0] = v
        data[k] = arr
    np.savez(path, **data)


def load_result(path):
    if not path.endswith('.npz'):
        path = path + '.npz'
    with np.load(path, allow_pickle=True) as L:
        return {k: L[k][0] for k in L.files}


def build_manifest(stages):
    from dec_params import dec_params
    import platform
    import sys
    hashes = [file_hash(os.path.join(ROOT_DIR, f)) for f in SOURCE_FILES]
    if len(set(hashes)) != len(hashes):
        raise AssertionError('Source-file hash collision or duplicate file listing.')
    manifest = {
        'run_timestamp': timestamp(),
        'stages': list(stages),
        'parameters': dec_params(),
        'python_version': sys.version,
        'platform': platform.platform(),
        'status': ('source-frozen partial stage; full-campaign status is '
                   'established only by the independent audit'),
        'source_files': list(SOURCE_FILES),
        'source_bytes': [os.path.getsize(os.path.join(ROOT_DIR, f))
                         for f in SOURCE_FILES],
        'source_hash': hashes,
        'final_source_hash': list(hashes),
        'source_unchanged': True,
    }
    return manifest


def save_manifest(manifest):
    ensure_dirs()
    save_result(os.path.join(TRACE_DIR, 'campaign_manifest'), manifest=manifest)


def load_manifest():
    return load_result(os.path.join(TRACE_DIR, 'campaign_manifest'))['manifest']


def current_hashes(manifest):
    return [file_hash(os.path.join(ROOT_DIR, f))
            for f in manifest['source_files']]


def assert_manifest_entry(S, manifest, label):
    sm = S.get('source_manifest')
    if (sm is None or sm['source_hash'] != manifest['source_hash']
            or sm['source_files'] != manifest['source_files']):
        raise AssertionError('%s does not match the present source manifest.' % label)


def recheck_sources(manifest, label):
    if current_hashes(manifest) != manifest['source_hash']:
        raise AssertionError('Source files changed while %s was executing.' % label)


def finalize_manifest(manifest):
    manifest['final_source_hash'] = current_hashes(manifest)
    manifest['source_unchanged'] = (manifest['final_source_hash']
                                    == manifest['source_hash'])
    if not manifest['source_unchanged']:
        manifest['status'] = 'INVALID: source files changed during campaign'
    save_manifest(manifest)
    if not manifest['source_unchanged']:
        raise AssertionError('Campaign source tree changed during execution.')


def _fmt_num(v):
    """Full-precision round-trippable numeric text; NaN/Inf explicit."""
    if isinstance(v, (bool, np.bool_)):
        return 'true' if v else 'false'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    v = float(v)
    if math.isnan(v):
        return 'NaN'
    if math.isinf(v):
        return 'Inf' if v > 0 else '-Inf'
    return repr(v)


def write_trace_csv(path, columns):
    """columns: list of (name, array-or-list). Vector columns expand to
    name_1..name_k exactly like MATLAB writetable; scalars keep the name.
    Logical columns are written as true/false, text columns quoted CSV."""
    import csv
    n = None
    expanded = []
    for name, vals in columns:
        if isinstance(vals, np.ndarray) and vals.ndim == 2:
            for j in range(vals.shape[1]):
                colname = name if vals.shape[1] == 1 else '%s_%d' % (name, j + 1)
                expanded.append((colname, vals[:, j]))
        else:
            if isinstance(vals, np.ndarray):
                vals = vals.ravel()
            expanded.append((name, list(vals)))
        if n is None:
            n = len(expanded[-1][1])
        elif len(expanded[-1][1]) != n:
            raise AssertionError('Trace column length mismatch: %s' % name)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in expanded])
        for i in range(n):
            row = []
            for _, vals in expanded:
                v = vals[i]
                if isinstance(v, str):
                    row.append(v)
                elif isinstance(v, (bool, np.bool_)):
                    row.append('true' if v else 'false')
                else:
                    row.append(_fmt_num(v))
            w.writerow(row)
    return [c[0] for c in expanded]


def read_trace_csv(path):
    """Return (names, dict name->np.array). Numeric columns become float
    arrays (true/false -> 1/0); text columns become lists of str."""
    import csv
    with open(path, 'r', newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    names = rows[0]
    data = {name: [] for name in names}
    for row in rows[1:]:
        for name, cell in zip(names, row):
            data[name].append(cell)
    out = {}
    for name, cells in data.items():
        if cells and all(c in ('true', 'false') for c in cells):
            out[name] = np.array([c == 'true' for c in cells])
            continue
        numeric = True
        vals = []
        for c in cells:
            if c == '':
                # empty numeric cell -> NaN; empty text cell stays '' below
                vals.append(math.nan)
                continue
            try:
                vals.append(float(c))
            except ValueError:
                numeric = False
                break
        if numeric and cells and any(c != '' for c in cells):
            out[name] = np.array(vals, dtype=float)
        else:
            out[name] = list(cells)
    return names, out


def csv_numeric_equal(A, B):
    """Tolerance from the MATLAB audit: exact first, else 1e-12 relative;
    NaN positions and signed infinities must agree exactly."""
    A = np.asarray(A, dtype=float).ravel()
    B = np.asarray(B, dtype=float).ravel()
    if A.shape != B.shape:
        return False
    nanA, nanB = np.isnan(A), np.isnan(B)
    if not np.array_equal(nanA, nanB):
        return False
    infA, infB = np.isinf(A), np.isinf(B)
    if not np.array_equal(infA, infB):
        return False
    if not np.array_equal(A[infA], B[infB]):
        return False
    fin = np.isfinite(A) & np.isfinite(B)
    return bool(np.all(np.abs(A[fin] - B[fin])
                       <= 1e-12 * np.maximum(1.0, np.abs(B[fin]))))


def text_equal(A, B):
    a = ['' if v is None else str(v) for v in np.asarray(A, dtype=object).ravel()]
    b = ['' if v is None else str(v) for v in np.asarray(B, dtype=object).ravel()]
    return a == b


def nan_safe_equal(A, B):
    """Deep NaN-safe equality for nested dicts/lists/arrays/scalars."""
    if isinstance(A, dict) and isinstance(B, dict):
        if set(A.keys()) != set(B.keys()):
            return False
        return all(nan_safe_equal(A[k], B[k]) for k in A)
    if isinstance(A, (list, tuple)) and isinstance(B, (list, tuple)):
        return len(A) == len(B) and all(nan_safe_equal(a, b)
                                        for a, b in zip(A, B))
    if isinstance(A, np.ndarray) or isinstance(B, np.ndarray):
        A = np.asarray(A); B = np.asarray(B)
        if A.shape != B.shape:
            return False
        if A.dtype.kind in 'fc' or B.dtype.kind in 'fc':
            return csv_numeric_equal(A.astype(float), B.astype(float))
        if A.dtype == object or B.dtype == object:
            return all(nan_safe_equal(a, b) for a, b in zip(A.ravel(), B.ravel()))
        return bool(np.array_equal(A, B))
    if isinstance(A, str) or isinstance(B, str):
        return A == B
    if isinstance(A, (bool, np.bool_)) or isinstance(B, (bool, np.bool_)):
        return bool(A) == bool(B)
    try:
        fa, fb = float(A), float(B)
    except (TypeError, ValueError):
        return A == B
    if math.isnan(fa) and math.isnan(fb):
        return True
    if math.isinf(fa) or math.isinf(fb):
        return fa == fb
    return abs(fa - fb) <= 1e-12 * max(1.0, abs(fb))