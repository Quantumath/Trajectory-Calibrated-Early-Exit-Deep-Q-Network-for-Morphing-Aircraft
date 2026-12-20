"""Regenerate every paper figure from the audited same-source r2 results
(port of plot_paper_figs.m).

C11 compliance: 10-point figure text at the native single-column width
(8.8 cm), burst-window details and annotated reference lines. Vector PDF
output. Python default output is python_sim/figures; the MATLAB script
wrote to ../TAES_latex/figures (paper replacement happens at update time).
"""
import math
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

from evidence_io import (ROOT_DIR, RESULT_DIR, TRACE_DIR, FIG_DIR,
                         load_result, load_manifest, current_hashes)

RTD = 180.0 / math.pi
BLUE = (0.0, 0.35, 0.7)
ORANGE = (0.8, 0.3, 0.0)
GREEN = (0.1, 0.5, 0.2)


def _res(name):
    return os.path.join(RESULT_DIR, name)


def _setup():
    rcParams['font.family'] = 'serif'
    rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    rcParams['mathtext.fontset'] = 'stix'
    rcParams['font.size'] = 10
    rcParams['axes.titlesize'] = 10
    rcParams['axes.labelsize'] = 10
    rcParams['xtick.labelsize'] = 9
    rcParams['ytick.labelsize'] = 9
    rcParams['legend.fontsize'] = 9
    rcParams['axes.grid'] = True
    rcParams['grid.alpha'] = 0.35
    rcParams['grid.linewidth'] = 0.5
    rcParams['figure.facecolor'] = 'white'
    rcParams['savefig.facecolor'] = 'white'


def _fig(w_cm, h_cm):
    return plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54))


def _save(f, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    f.savefig(os.path.join(FIG_DIR, name), bbox_inches='tight', pad_inches=0.02)
    plt.close(f)


def plot_paper_figs(out_dir=None):
    audit_file = os.path.join(TRACE_DIR, 'campaign_evidence_audit.npz')
    if not os.path.isfile(audit_file):
        raise AssertionError('Run the independent audit before plotting.')
    C = load_manifest()
    if not C['source_unchanged']:
        raise AssertionError('The frozen campaign manifest is invalid.')
    if current_hashes(C) != C['source_hash']:
        raise AssertionError('A plotting input source differs from the frozen campaign.')
    global FIG_DIR
    if out_dir is not None:
        FIG_DIR = out_dir
    _setup()

    L = load_result(_res('r2_nominal'))
    S0, P = L['S'], L['P']

    # ---- fig8_tracking: nominal/stress errors and PPC boundaries ----
    f = _fig(8.8, 14)
    channel = ['roll error (deg)', 'pitch error (deg)', 'yaw error (deg)']
    for tag_index, tag in enumerate(('nominal', 'stress'), start=1):
        S = load_result(_res('r2_%s' % tag))['S']
        if S['envelope_exit']:
            raise AssertionError('Tracking figure requires a completed trajectory.')
        error_deg = (S['x'][:, 0:3] - S['cmd']) * RTD
        envelope_deg = S['lam'] * RTD
        t = S['t'][:, 0]
        for axis_index in range(3):
            ax = f.add_subplot(3, 2, 2 * axis_index + tag_index)
            ax.plot(t, error_deg[:, axis_index], color=BLUE, linewidth=0.9,
                    label='error')
            ax.plot(t, envelope_deg[:, axis_index], 'k--', linewidth=0.7,
                    label=r'$+\lambda$')
            ax.plot(t, -envelope_deg[:, axis_index], 'k--', linewidth=0.7,
                    label=r'$-\lambda$')
            yl = ax.get_ylim()
            for tb in (12.5, 13.5):
                ax.plot([tb, tb], yl, color=(0.7, 0.7, 0.7), linestyle=':',
                        linewidth=0.7)
            ax.set_xlim(0, 20)
            if axis_index == 0:
                ax.set_title('%s: error and $\\pm\\lambda$'
                             % ('Nominal' if tag_index == 1 else 'Stress'))
                if tag_index == 1:
                    ax.legend(loc='lower right', framealpha=0.9)
            ax.set_ylabel(channel[axis_index])
            if axis_index == 2:
                ax.set_xlabel('t (s)')
    f.tight_layout(pad=0.4)
    _save(f, 'fig8_tracking_envelope.pdf')

    # ---- fig2_decision: nominal supervisory and torque decisions ----
    t0 = S0['t'][:, 0]
    f = _fig(8.8, 13)
    ax = f.add_subplot(4, 1, 1)
    ax.plot(t0, S0['theta'][:, 0], color=BLUE, linewidth=1.0)
    ax.plot([10, 17], [P['theta_f'], P['theta_f']], 'k--', linewidth=0.8)
    ax.set_ylabel(r'$\theta$ (deg)')
    ax.set_xlim(10, 17)
    ax.set_title('Morphing position')
    ax = f.add_subplot(4, 1, 2)
    ax.plot(t0, S0['scheduler_v_cmd'][:, 0], 'k:', linewidth=1.0, label='scheduler')
    ax.plot(t0, S0['v'][:, 0], color=ORANGE, linewidth=1.0, label='applied ZOH')
    ax.set_ylabel('rate (deg/s)')
    ax.set_xlim(10, 17)
    ax.legend(loc='lower right')
    ax.set_title('Throttle--pause--resume decision')
    ax = f.add_subplot(4, 1, 3)
    ax.plot(t0, S0['margin'][:, 0], color=BLUE, linewidth=1.0)
    ax.plot([10, 17], [0, 0], 'k--', linewidth=0.8)
    ax.plot([10, 17], [P['m0'], P['m0']], 'r:', linewidth=0.8)
    ax.set_ylabel('m (Nm)')
    ax.set_xlim(10, 17)
    ax.set_title('Margin: dashed 0, dotted $m_0$')
    ax = f.add_subplot(4, 1, 4)
    for j, lab in enumerate(('roll', 'pitch', 'yaw')):
        ax.plot(t0, S0['u_app'][:, j], linewidth=0.8, label=lab)
    ax.plot([10, 17], [P['u_max'], P['u_max']], 'k--', linewidth=0.8)
    ax.plot([10, 17], [-P['u_max'], -P['u_max']], 'k--', linewidth=0.8)
    ax.set_ylabel(r'$u^*$ (Nm)')
    ax.set_xlabel('t (s)')
    ax.set_xlim(10, 17)
    ax.legend(loc='upper right', ncol=3)
    ax.set_title('Applied torque and hard box')
    f.tight_layout(pad=0.4)
    _save(f, 'fig2_decision.pdf')

    # ---- fig3_filter: execution decisions + dedicated burst zoom ----
    f = _fig(8.8, 16)
    ax = f.add_subplot(4, 1, 1)
    ax.plot(t0, S0['dev'][:, 0], color=BLUE, linewidth=1.0)
    ax.set_ylabel(r'$\|u^*-u_{nom}\|$ (Nm)')
    ax.set_xlim(10, 17)
    ax.set_title('Filter deviation (minimal-deviation projection)')
    ax = f.add_subplot(4, 1, 2)
    ax.plot(t0, S0['delta_qp'][:, 0], color=ORANGE, linewidth=1.0)
    ax.set_ylabel(r'$\delta$ (Nm$\cdot$rad/s)')
    ax.set_xlim(10, 17)
    ax.set_title(r'CBF relaxation $\delta(t)$: active only at demand peaks')
    ib = (t0 >= 12.3) & (t0 <= 13.8)
    ax = f.add_subplot(4, 1, 3)
    ax.plot(t0[ib], S0['delta_qp'][ib, 0], color=ORANGE, linewidth=1.0)
    ax.set_xlim(12.3, 13.8)
    ax.set_ylabel(r'$\delta$ (Nm$\cdot$rad/s)')
    ax.set_xlabel('t (s)')
    ax.set_title('Burst-window detail')
    ax = f.add_subplot(4, 1, 4)
    ax.plot(t0, S0['gate'][:, 0], color=GREEN, linewidth=1.0)
    ax.set_ylabel('g(t)')
    ax.set_xlabel('t (s)')
    ax.set_xlim(10, 17)
    ax.set_ylim(0, 1.1)
    ax.set_title('Admission-gate diagnostic (critic disabled by default)')
    f.tight_layout(pad=0.4)
    _save(f, 'fig3_filter.pdf')

    # ---- fig5_scheduler_grid: empirical comparison, not a certificate ----
    Q = load_result(_res('r2_scheduler_stress'))['SC']['table']
    amps = sorted(set(Q['amplitude']))
    freqs = sorted(set(Q['frequency']))
    TM = np.full((len(amps) * len(freqs), 2), math.nan)
    TV = np.full_like(TM, math.nan)
    for k in range(len(Q['amplitude'])):
        ia = amps.index(Q['amplitude'][k])
        ifreq = freqs.index(Q['frequency'][k])
        scenario = ia + len(amps) * ifreq
        col = 0 if Q['scheduler'][k] == 'margin' else 1
        TM[scenario, col] = Q['T_morph_s'][k]
        TV[scenario, col] = Q['rate_TV'][k]
    if not (np.all(np.isfinite(TM)) and np.all(np.isfinite(TV))):
        raise AssertionError('Incomplete scheduler grid.')
    f = _fig(8.8, 12)
    x = np.arange(TM.shape[0])
    w = 0.38
    ax = f.add_subplot(2, 1, 1)
    ax.bar(x - w / 2, TM[:, 0], w, color=BLUE, label='Margin law')
    ax.bar(x + w / 2, TM[:, 1], w, color=ORANGE, label='Bang-bang RG')
    ax.set_ylabel(r'$T_{morph}$ (s)')
    ax.set_title('Paired scheduler comparison (32 scenarios)')
    ax.legend(loc='upper left')
    ax = f.add_subplot(2, 1, 2)
    ax.bar(x - w / 2, TV[:, 0], w, color=BLUE)
    ax.bar(x + w / 2, TV[:, 1], w, color=ORANGE)
    ax.set_ylabel(r'$\Sigma|\Delta v|$ (deg/s)')
    ax.set_xlabel('Scenario: increasing frequency within each amplitude block')
    f.tight_layout(pad=0.4)
    _save(f, 'fig5_scheduler_grid.pdf')

    # ---- fig4_montecarlo: 200-run robustness ----
    MC = load_result(_res('r2_montecarlo'))['MC']
    f = _fig(8.8, 12)
    ax = f.add_subplot(2, 2, (1, 2))
    bp = ax.boxplot([MC['rmse'][:, j] for j in range(3)],
                    tick_labels=['roll', 'pitch', 'yaw'], showfliers=True)
    ax.set_ylabel('full-horizon RMSE (deg)')
    ax.set_title('200-run Monte Carlo: %d/%d success'
                 % (int(np.sum(MC['success'])), len(MC['success'])))
    ax = f.add_subplot(2, 2, 3)
    tm_ok = MC['T_morph'][MC['success']]
    ax.hist(tm_ok, bins=15, color=(0.3, 0.5, 0.8), edgecolor='white', linewidth=0.3)
    # No independently established completion bound is plotted as a guarantee.
    ax.set_xlabel(r'$T_{morph}$ (s)')
    ax.set_ylabel('count')
    ax.set_title('Completion-time distribution')
    ax = f.add_subplot(2, 2, 4)
    ax.hist(MC['pert'][:, 3], bins=12, color=(0.7, 0.5, 0.3),
            edgecolor='white', linewidth=0.3)
    ax.set_xlabel(r'$u_{max}/u_{max,0}$')
    ax.set_ylabel('count')
    ax.set_title('Actuator degradation')
    f.tight_layout(pad=0.4)
    _save(f, 'fig4_montecarlo.pdf')

    # ---- fig6_sensitivity: 6 sweeps, T_morph + roll RMSE ----
    Sv = load_result(_res('r2_sensitivity'))['Sv']
    f = _fig(8.8, 18)
    nms = ['u_max', 'd1', 'burst_dur', 'burst_t0', 'obs_bias', 'tau_m']
    lbl = [r'$u_{max}$ (Nm)', r'$d_1$ (norm.)', 'burst duration (s)',
           'burst onset (s)', 'known CG fraction', r'$\tau_m$ (s)']
    for i, nm in enumerate(nms):
        m = Sv[nm]
        ax = f.add_subplot(3, 2, i + 1)
        ax.plot(m['vals'], m['T_morph'], 'o-', color=BLUE, linewidth=1.0,
                markersize=4)
        ax.set_ylabel(r'$T_{morph}$ (s)')
        ax.tick_params(axis='y', labelcolor=BLUE)
        ax2 = ax.twinx()
        ax2.plot(m['vals'], m['rmse'][:, 0], 's--', color=ORANGE, linewidth=1.0,
                 markersize=4)
        ax2.set_ylabel(r'roll RMSE$_{ss}$ (deg)')
        ax2.tick_params(axis='y', labelcolor=ORANGE)
        ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax2.grid(False)
        ax.set_xlabel(lbl[i])
        ax.set_title(lbl[i])
        ax.tick_params(axis='x', labelsize=8)
        # Only endpoint ticks: 9 sweep samples otherwise crowd the axis.
        ax.set_xticks([m['vals'][0], m['vals'][-1]])
        ax.set_xlim(m['vals'][0], m['vals'][-1])
        ax.margins(x=0.06)
    f.tight_layout(pad=0.8, h_pad=1.4, w_pad=1.2)
    _save(f, 'fig6_sensitivity.pdf')

    # ---- fig7_gate_ablation: critic norm + Bellman error ----
    f = _fig(8.8, 11)
    gfiles = ['r2_gate_G2_QPnoGate', 'r2_gate_G3_softGate']
    glab = ['G2: optional critic, no gate', 'G3: optional critic, soft gate']
    gcol = [ORANGE, BLUE]
    ax = f.add_subplot(2, 1, 1)
    for i, gf in enumerate(gfiles):
        G = load_result(_res(gf))['S']
        ax.plot(G['t'][:, 0], G['Wnorm'][:, 0], color=gcol[i], linewidth=1.0,
                label=glab[i])
    ax.set_ylabel(r'$\|W_c\|$')
    ax.set_xlim(0, 20)
    ax.legend(loc='upper left')
    ax.set_title('Critic weights: bounded, not proven convergent')
    ax = f.add_subplot(2, 1, 2)
    for i, gf in enumerate(gfiles):
        G = load_result(_res(gf))['S']
        ax.plot(G['t'][:, 0], np.abs(G['delta_B'][:, 0]), color=gcol[i],
                linewidth=0.8)
    ax.set_ylabel(r'$|\delta_B|$')
    ax.set_xlabel('t (s)')
    ax.set_xlim(0, 20)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.set_title('Bellman error magnitude')
    f.tight_layout(pad=0.4)
    _save(f, 'fig7_gate_ablation.pdf')

    print('paper figures regenerated')


if __name__ == '__main__':
    plot_paper_figs()