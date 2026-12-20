"""Two-phase prescribed-time disturbance observer (port of ptfdo_step.m).

Phase 1: bounded fuzzy initialization + integral correction + PT input.
Phase 2 (t >= Td): freeze the fuzzy vector; linear incremental observer.

O is a dict with keys: Z, eta (m_fuzzy,3), dhat, ez, df, dc, frozen.
"""
import numpy as np


def new_observer(P):
    return {
        'Z': np.zeros(3),
        'eta': np.zeros((P['m_fuzzy'], 3)),
        'dhat': np.zeros(3),
        'ez': np.zeros(3),
        'df': np.zeros(3),
        'dc': np.zeros(3),
        'frozen': False,
    }


def fuzzy_basis(ez, P):
    centers = np.linspace(-P['Lz'], P['Lz'], P['m_fuzzy'])
    sigma = P['Lz'] / 4.0
    phi = np.zeros((P['m_fuzzy'], 3))
    for i in range(3):
        col = np.exp(-(ez[i] - centers) ** 2 / (2 * sigma ** 2))
        phi[:, i] = col / max(col.sum(), 1e-9)
    return phi


def ptfdo_step(O, w, F_est, B_u, P, dt, t):
    """One forward-Euler observer update; returns the updated O dict."""
    ez = w - O['Z']
    nez = float(np.linalg.norm(ez))

    if (not O['frozen']) and t >= P['Td']:
        # Freeze the previously accepted projected output O.df.
        O['frozen'] = True

    if not O['frozen']:
        phi = fuzzy_basis(ez, P)
        df = (O['eta'] * phi).sum(axis=0)
        df = np.clip(df, -P['dhat_cap'], P['dhat_cap'])
    else:
        df = O['df']
        phi = np.zeros((P['m_fuzzy'], 3))

    # No total-estimate saturation: the second phase stays linear.
    dhat = df + O['dc']

    if not O['frozen']:
        pt_gain = (2.0 ** 0.25 * np.pi / (2 * P['r1'] * P['Td'])
                   * (1 + nez ** (2 * P['r1'])) / max(nez, P['rho0']) ** P['r1'])
        pt_gain = min(pt_gain, P['pt_cap'])
        pt_term = pt_gain * ez
        sig_r2 = np.abs(ez) ** P['r2'] * np.sign(ez)
        Zdot = F_est + B_u + dhat + P['k1'] * ez + P['k2'] * sig_r2 + pt_term
        etadot = P['gamma_eta'] * (phi * (P['eta_boost'] * ez)[None, :]
                                   - P['kappa'] * O['eta'])
        O['eta'] = O['eta'] + etadot * dt
        # Bound the initialization-state accumulation; released at Td.
        O['dc'] = np.clip(O['dc'] + dt * P['gamma_di'] * ez,
                          -P['dc_cap'], P['dc_cap'])
        O['df'] = df
    else:
        Zdot = F_est + B_u + dhat + P['k1'] * ez
        # No saturation in this phase: it would invalidate the linear model.
        O['dc'] = O['dc'] + dt * P['gamma_di'] * ez

    O['Z'] = O['Z'] + Zdot * dt
    O['dhat'] = dhat
    O['ez'] = ez
    return O