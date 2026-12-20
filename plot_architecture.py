"""Fig.1: two-layer decision architecture diagram (port of plot_architecture.m).

Vector PDF via matplotlib (Agg). The MATLAB exportgraphics crash is
irrelevant here; the figure is cropped tightly to content, matching the
exportgraphics behaviour rather than the full-page print fallback.
"""
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from evidence_io import FIG_DIR


def _box(ax, x, y, w, h, fc, txt='', fs=10):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0,rounding_size=0.12',
        facecolor=fc, edgecolor=(0.3, 0.3, 0.3), linewidth=0.8,
        mutation_aspect=0.85))
    if txt:
        ax.text(x + w / 2, y + h / 2, txt, fontsize=fs,
                ha='center', va='center')


def _arrow(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], 'k-', linewidth=0.9)
    ang = math.atan2(y2 - y1, x2 - x1)
    L = 0.18
    ax.plot([x2, x2 - L * math.cos(ang - 0.4)],
            [y2, y2 - L * math.sin(ang - 0.4)], 'k-', linewidth=0.9)
    ax.plot([x2, x2 - L * math.cos(ang + 0.4)],
            [y2, y2 - L * math.sin(ang + 0.4)], 'k-', linewidth=0.9)


def plot_architecture(out_dir=None):
    target = out_dir if out_dir is not None else FIG_DIR
    os.makedirs(target, exist_ok=True)
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['font.size'] = 10
    f = plt.figure(figsize=(8.8 / 2.54, 7.5 / 2.54), facecolor='white')
    ax = f.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.5)

    # ---- supervisory layer ----
    _box(ax, 0.3, 6.3, 9.4, 1.9, (0.93, 0.96, 1.0))
    ax.text(0.5, 7.9, 'Supervisory decision layer', fontsize=10,
            fontweight='bold')
    # Font sizes tuned so no label overflows its box at 8.8 cm width
    # (the MATLAB 10 pt labels overflowed in the same geometry).
    _box(ax, 0.6, 6.5, 2.6, 1.0, 'white', 'Margin  m(t)', fs=8.5)
    _box(ax, 3.7, 6.5, 2.6, 1.0, 'white', r'Scheduler  $\sigma(m)$', fs=8)
    _box(ax, 6.8, 6.5, 2.6, 1.0, 'white', 'Morph rate  v(t)', fs=8)
    _arrow(ax, 3.2, 7.0, 3.7, 7.0)
    _arrow(ax, 6.3, 7.0, 6.8, 7.0)

    # ---- execution layer ----
    _box(ax, 0.3, 3.4, 9.4, 2.4, (0.95, 1.0, 0.95))
    ax.text(0.5, 5.5, 'Execution decision layer', fontsize=10,
            fontweight='bold')
    _box(ax, 0.6, 4.3, 2.4, 0.9, 'white', 'PPC backbone\ncritic (opt.)', fs=8)
    _box(ax, 3.5, 4.3, 2.6, 0.9, 'white', 'CBF-QP safety filter', fs=7.5)
    _box(ax, 6.8, 4.3, 2.6, 0.9, 'white', 'Torque  u*(t)', fs=8.5)
    _arrow(ax, 3.0, 4.75, 3.5, 4.75)
    _arrow(ax, 6.1, 4.75, 6.8, 4.75)
    _box(ax, 3.5, 3.55, 2.6, 0.55, (1.0, 0.97, 0.9),
         'Gate g(t): learn / freeze', fs=6.5)
    _arrow(ax, 4.8, 4.3, 4.8, 4.1)
    ax.text(1.8, 4.05, r'$u_{nom}$', fontsize=10, ha='center')

    # ---- observer ----
    _box(ax, 0.6, 1.9, 3.0, 1.0, (1.0, 0.95, 0.95),
         r'PTFDO  $\rightarrow$  $\hat{d}$', fs=9)
    _arrow(ax, 2.1, 2.9, 2.1, 3.4)
    ax.text(2.35, 3.15, r'$\hat{d}$', fontsize=10)
    _arrow(ax, 1.2, 2.9, 1.2, 6.3)
    ax.text(0.55, 5.9, r'$\hat{d}$', fontsize=10)

    # ---- plant ----
    _box(ax, 5.0, 1.9, 4.4, 1.0, (0.95, 0.95, 0.95), 'Morphing vehicle plant', fs=9)
    # u* arrow starts at the Torque box bottom edge (y=4.3), not inside it
    _arrow(ax, 8.1, 4.3, 8.1, 2.9)
    ax.text(8.22, 3.6, 'u*', fontsize=10)
    _arrow(ax, 8.7, 6.5, 8.7, 2.9)
    ax.text(8.9, 5.9, 'v', fontsize=10)
    _arrow(ax, 5.0, 2.4, 3.6, 2.4)
    ax.text(4.3, 2.55, 'states', fontsize=8, ha='center')

    # ---- safety annotations ----
    ax.text(5.0, 0.9, 'Hard torque box; conditional envelope rows',
            fontsize=9, ha='center')
    ax.text(5.0, 0.45, 'Endpoint checks are not a full-domain certificate',
            fontsize=9, ha='center')

    f.savefig(os.path.join(target, 'fig1_architecture.pdf'),
              bbox_inches='tight', pad_inches=0.02)
    plt.close(f)
    print('architecture figure regenerated')


if __name__ == '__main__':
    plot_architecture()