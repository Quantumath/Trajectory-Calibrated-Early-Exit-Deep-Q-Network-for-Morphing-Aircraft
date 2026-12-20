"""Critic replay consistent with the nominal-policy mapping (critic_step.m).

C.uc is the correction executed during the current transition, computed
after the preceding update. The new correction is for the next cycle.
Both the online cost and replay use exactly the same componentwise
nominal projection as run_decision_sim.
"""
import numpy as np


def project_nominal_policy(u_back, u_adp, P):
    """Componentwise nominal-policy projection shared by control and critic."""
    a = P['u_nom_cap']
    u_back = np.asarray(u_back, dtype=float).reshape(3)
    u_adp = np.asarray(u_adp, dtype=float).reshape(3)
    u = np.zeros(3)
    for i in range(3):
        if u_back[i] < -a:
            u[i] = max(-a, u_back[i] + u_adp[i])
        elif u_back[i] > a:
            u[i] = min(a, u_back[i] + u_adp[i])
        else:
            u[i] = max(-a, min(a, u_back[i] + u_adp[i]))
    return u


def critic_basis(s):
    s = np.asarray(s, dtype=float).reshape(3)
    return np.concatenate([s, s ** 2 / (1.0 + float(s @ s))])


def critic_basis_grad(s):
    s = np.asarray(s, dtype=float).reshape(3)
    n2 = 1.0 + float(s @ s)
    d2 = 2.0 * np.diag(s) / n2 - 2.0 * np.outer(s ** 2, s) / n2 ** 2
    return np.vstack([np.eye(3), d2])


def new_critic(P):
    M = P['M_replay']
    n = P['N_critic']
    return {
        'Wc': 0.1 * np.ones(n),
        'buf_sigma': np.zeros((n, M)),
        'buf_delta': np.zeros(M),
        'n_buf': 0,
        'n_seen': 0,
        'uc': np.zeros(3),
        'buf_s': np.zeros((3, M)),
        'buf_sdot': np.zeros((3, M)),
        'buf_B': np.zeros((3, 3, M)),
        'buf_uback': np.zeros((3, M)),
        'buf_drift': np.zeros((3, M)),
        'buf_s_eff': np.zeros((3, M)),
        'buf_drifts': np.zeros(M),
        'last_replay_consistent': True,
        'last_replay_admitted': False,
        'replay_mismatch_max': 0.0,
        'sigma_last': 0.0,
        'sigma_vec_last': np.zeros(n),
        'delta_B_last': 0.0,
        'delta_B_exec_last': 0.0,
    }


def critic_step(C, s, sdot, u_applied, P, dt, gate, u_back, B, drift,
                s_eff, drift_s):
    s = np.asarray(s, dtype=float).reshape(3)
    sdot = np.asarray(sdot, dtype=float).reshape(3)
    u_back = np.asarray(u_back, dtype=float).reshape(3)
    u_applied = np.asarray(u_applied, dtype=float).reshape(3)
    phi_s = critic_basis(s)
    grad_phi = critic_basis_grad(s)
    u_policy = project_nominal_policy(u_back, np.linalg.pinv(B) @ C['uc'], P)
    r_cost = P['Q_adp'] * float(s @ s) + P['R_adp'] * float(u_policy @ u_policy)
    sigma_vec = grad_phi @ sdot - P['gamma_d'] * phi_s
    delta_B = r_cost + float(C['Wc'] @ sigma_vec)
    C['delta_B_exec_last'] = (P['Q_adp'] * float(s @ s)
                              + P['R_adp'] * float(u_applied @ u_applied)
                              + float(C['Wc'] @ sigma_vec))

    # Off-policy replay: preserve the stored transition regressor; only
    # the state-dependent running cost is recomputed with current weights.
    replay_term = np.zeros(P['N_critic'])
    replay_mismatch = np.zeros(C['n_buf'])
    for p in range(C['n_buf']):
        sp_state = C['buf_s'][:, p]
        Gp = critic_basis_grad(sp_state)
        ucp = -P['u_bar'] * np.tanh(
            0.5 / P['R_adp'] * (Gp.T @ C['Wc']) / P['u_bar'])
        upp = project_nominal_policy(
            C['buf_uback'][:, p],
            np.linalg.pinv(C['buf_B'][:, :, p]) @ ucp, P)
        sp = C['buf_sigma'][:, p]
        dp = (P['Q_adp'] * float(sp_state @ sp_state)
              + P['R_adp'] * float(upp @ upp) + float(C['Wc'] @ sp))
        replay_mismatch[p] = C['buf_delta'][p] - dp
        replay_term += sp * dp / (1.0 + float(sp @ sp))
    if replay_mismatch.size == 0:
        C['replay_mismatch_max'] = 0.0
    else:
        C['replay_mismatch_max'] = float(np.max(np.abs(replay_mismatch)))

    ell_c = math_tanh(float(C['Wc'] @ C['Wc']) / P['ell0'])
    Wdot = -gate * (P['alpha_c1'] * ell_c * C['Wc'] + P['alpha_c2'] * (
        sigma_vec * delta_B / (1.0 + float(sigma_vec @ sigma_vec))
        + replay_term))
    Wnew = C['Wc'] + Wdot * dt
    nw = float(np.linalg.norm(Wnew))
    if nw > P['Wc_max']:
        Wnew = P['Wc_max'] * Wnew / nw
    C['Wc'] = Wnew
    C['uc'] = -P['u_bar'] * np.tanh(
        0.5 / P['R_adp'] * (grad_phi.T @ C['Wc']) / P['u_bar'])
    C['delta_B_last'] = delta_B
    C['sigma_last'] = float(np.linalg.norm(sigma_vec))
    C['sigma_vec_last'] = sigma_vec
    C['last_replay_admitted'] = gate >= 1 - 1e-9
    if C['last_replay_admitted']:
        C['n_seen'] += 1
        idx = (C['n_seen'] - 1) % P['M_replay']
        C['buf_sigma'][:, idx] = sigma_vec
        C['buf_delta'][idx] = delta_B
        C['buf_s'][:, idx] = s
        C['buf_sdot'][:, idx] = sdot
        C['buf_B'][:, :, idx] = B
        C['buf_uback'][:, idx] = u_back
        C['buf_drift'][:, idx] = np.asarray(drift).reshape(3)
        C['buf_s_eff'][:, idx] = np.asarray(s_eff).reshape(3)
        C['buf_drifts'][idx] = drift_s
        C['n_buf'] = min(C['n_buf'] + 1, P['M_replay'])
    return C


def math_tanh(x):
    import math
    return math.tanh(x)