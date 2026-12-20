"""Decision-architecture plant model (Python port of Model_Dynamic_Dec.m).

Attitude dynamics of the hypersonic morphing vehicle.
P['theta'] (deg) and P['v'] (deg/s) are set by the scheduler each step
BEFORE calling this function; P['u_applied'] is the decided torque (Nm).

Disturbance model (Assumption 3):
    D = D_exo(t) + D_theta(theta, v),  ||D_theta|| <= d1*v (linear model)
"""
import math

import numpy as np


def model_dynamic_dec(t, x, P):
    """Return (dy, D_true); x = [gamma phi psi p q r]."""
    gamma, phi, psi = x[0], x[1], x[2]
    p, q, r = x[3], x[4], x[5]

    # ---- inertia uncertainty (fixed multiplicative perturbation) ----
    Ix = P['Ix'] * P['inertia_scale']
    Iy = P['Iy'] * P['inertia_scale']
    Iz = P['Iz'] * P['inertia_scale']
    Ixz = P['Ixz'] * P['inertia_scale']
    Ifen = Ix * Iz - Ixz ** 2

    M_app = np.asarray(P['u_applied'], dtype=float).reshape(3)

    # gravity-static moment (mass-center offset); the controller only
    # knows a biased estimate -> steady residual the observer must learn.
    S0x = P['S0x_base'] + P['S0x_theta'] * (P['theta'] / P['theta_f'])
    arm = S0x * P['M0'] + 2 * P['S1x'] * P['M1']
    M_SG = 9.8 * np.array([0.0,
                           -arm * math.cos(phi) * math.cos(gamma),
                           arm * math.cos(phi) * math.sin(gamma)])

    # rate-dependent structural coupling: only M_SD scales with k_v.
    k_v = P['k_v_base'] + P['k_v_gain'] * (P['v'] / P['v_nom'])
    M_SD = 2.0 * np.array([
        -P['dot_I1x'] * p - (q * r) * P['I1x'],
        -q * P['dot_I1y'] + (q * r) * P['I1y'],
        -r * (P['dot_I1x'] + P['dot_I1y']) - p * q * (P['I1y'] - P['I1x']),
    ])
    M_S = M_SG + M_SD * k_v
    M_dyn = M_app + M_S

    # ---- exogenous disturbance: sinusoids + configurable pulses ----
    fd = P.get('dist_freq_scale', 1.0)
    d_exo = P['d_amp'] * np.array([
        math.sin(2 * math.pi * fd * t) + 2 * math.sin(math.pi * fd * t / 2),
        2 * math.sin(2 * math.pi * fd * t) + 4 * math.sin(math.pi * fd * t / 2),
        2 * math.sin(2 * math.pi * fd * t) + 4 * math.sin(math.pi * fd * t / 2),
    ])
    for b in P['bursts']:
        if b[0] <= t <= b[1]:
            d_exo = d_exo + b[2:5]

    # morphing-rate-proportional disturbance component (Assumption 3)
    vn = P['v'] / P['v_nom']
    model = P['morph_model']
    if model == 'saturating':
        fshape = 1.3 * (1.0 - math.exp(-vn / 0.8))
    elif model == 'hysteretic':
        fshape = vn * (1.0 + 0.3 * P['hyst_sign'])
    else:
        fshape = vn
    d_theta = P['d1'] * fshape * P['d_theta_dir']
    D_true = d_exo + d_theta

    # ---- rigid-body rotational dynamics ----
    dot_p = (Ixz * (Ix - Iy + Iz) * p * q / Ifen
             - q * r * (Iz * (Iz - Iy) + Ixz ** 2) / Ifen
             + (Iz * M_dyn[0] + Ixz * M_dyn[2]) / Ifen + D_true[0])
    dot_q = ((Iz - Ix) * p * r - Ixz * (p ** 2 - r ** 2)
             + M_dyn[1]) / Iy + D_true[1]
    dot_r = ((Ix * (Ix - Iy) + Ixz ** 2) * p * q / Ifen
             - q * r * Ixz * (Ix - Iy + Iz) / Ifen
             + (Ixz * M_dyn[0] + Ix * M_dyn[2]) / Ifen + D_true[2])

    # ---- kinematics ----
    dgamma = p + math.tan(phi) * math.cos(gamma) * r + math.tan(phi) * math.sin(gamma) * q
    dphi = -math.sin(gamma) * r + math.cos(gamma) * q
    dpsi = math.cos(gamma) / math.cos(phi) * r + math.sin(gamma) / math.cos(phi) * q

    dy = np.array([dgamma, dphi, dpsi, dot_p, dot_q, dot_r])
    return dy, D_true