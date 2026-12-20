"""Baseline B6: bang-bang reference governor (scheduler_rg.m).

Morph at full rate whenever the instantaneous margin is positive,
freeze otherwise. No proportional throttling, no recovery theory.
"""
import numpy as np


def scheduler_rg(theta, u_nom, P):
    m = P['u_max'] - float(np.max(np.abs(u_nom))) - P['eps_h']
    if theta >= P['theta_f']:
        v = 0.0
    elif m > 0:
        v = P['v_nom']
    else:
        v = 0.0
    return v, m