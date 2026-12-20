"""Supervisory saturation-margin morphing scheduler (scheduler_step.m).

m = u_max - max|u_nom| - eps_h
sigma = 1 (m>=m0); (m/m0)^p (0<m<m0); 0 (m<=0)
v = v_nom * sigma(m), capped at v_max; zero at the target.
"""
import numpy as np


def scheduler_step(theta, u_nom, P):
    m = P['u_max'] - float(np.max(np.abs(u_nom))) - P['eps_h']
    if m >= P['m0']:
        sigma = 1.0
    elif m > 0:
        sigma = (m / P['m0']) ** P['p_sched']
    else:
        sigma = 0.0
    if theta >= P['theta_f']:
        v = 0.0
        sigma = 0.0
    else:
        v = min(P['v_nom'] * sigma, P['v_max'])
    return v, m, sigma