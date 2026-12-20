"""Parameters for the decision-driven two-layer simulation (Python port).

Ported 1:1 from decision_sim/dec_params.m. Values follow the paper
(TAES_latex/main.tex). All angles in rad unless noted.

Data layout convention for the whole package: MATLAB structs -> Python
dicts; column vectors -> numpy arrays of shape (n,); histories ->
numpy arrays of shape (N, k) exactly as the MATLAB (N,k) matrices.
"""
import math

import numpy as np


def dec_params():
    P = {}
    DTR = math.pi / 180.0

    # ---- vehicle (from SimInial.m) ----
    P['Ix'] = 90.0
    P['Iy'] = 200.0
    P['Iz'] = 200.0
    P['Ixz'] = 0.0
    P['M0'] = 850.0
    P['M1'] = 52.0
    P['S1x'] = 0.05          # m, wing mass-center arm
    P['S0x_base'] = 0.002    # m, mass-center offset (~17 Nm static moment)
    P['I1x'] = 10.0
    P['I1y'] = 15.0
    P['dot_I1x'] = 1.0
    P['dot_I1y'] = 1.0
    P['inertia_known'] = 1.0            # controller inertia scale
    P['inertia_scale'] = 1.2            # actual plant inertia scale
    P['inertia_range'] = np.array([0.8, 1.3])  # certified effectiveness box
    P['S0x_theta'] = 0.0005             # m, extra CG shift over full morphing
    P['S0x_est_scale'] = 0.7            # controller knows only 70% of offset

    # ---- morphing task (decision variable) ----
    P['theta_f'] = 15.0                 # deg, target sweep
    P['T_nom'] = 2.0                    # s, mission-desired transition time
    P['v_nom'] = P['theta_f'] / P['T_nom']   # deg/s = 7.5
    P['v_max'] = 15.0                   # deg/s
    P['t_start'] = 12.0                 # s, morphing window start
    P['k_v_base'] = 0.0001              # structural coupling at v=0
    P['k_v_gain'] = 0.025               # extra coupling at v=v_nom

    # ---- disturbance (Assumption 3) ----
    P['d_amp'] = 0.01
    # bursts: [t_on, t_off, amp_roll, amp_pitch, amp_yaw]
    P['bursts'] = np.array([
        [8.0, 9.0, 0.10, 0.0, 0.0],
        [2.0, 3.0, 0.0, 0.20, 0.0],
        [4.0, 5.0, 0.0, 0.20, 0.20],
        [12.5, 13.5, 0.90, 0.75, 0.60],   # key scenario overlapping morphing
    ], dtype=float)
    P['d1'] = 0.06                      # rad/s^2 per (deg/s)
    P['d_theta_dir'] = np.array([0.4, 1.0, 0.6])

    # ---- actuator ----
    P['u_max'] = 200.0                  # Nm per channel

    # ---- PTFDO (paper Table 1) ----
    P['Td'] = 0.5
    P['k1'] = 12.0
    P['k2'] = 1.5
    P['r1'] = 0.5
    P['r2'] = 0.8
    P['rho0'] = 0.005                   # origin regularization
    P['pt_cap'] = math.inf              # no cap: reaching proof requirement
    P['kappa'] = 0.01
    P['gamma_eta'] = 2.0
    P['eta_boost'] = 20.0
    P['gamma_di'] = 80.0
    P['dc_cap'] = 1.5
    P['Lz'] = 5.0
    P['m_fuzzy'] = 9
    P['eps_bar'] = 0.05
    P['Dbar_body'] = np.array([2.60, 2.40, 2.10])
    P['dhat_cap'] = 1.5                 # PT-phase numerical guard, rad/s^2

    # ---- PPC backbone (paper Table 3) ----
    P['c_ppc'] = 2.0
    P['Ks'] = 5.0
    P['alpha0'] = 0.5
    P['lam0'] = 8.0 * DTR               # initial envelope (rad)
    P['lam_inf'] = 0.5 * DTR            # terminal envelope (rad)
    P['beta_i'] = 0.35

    # ---- ADP (paper Table 4) ----
    P['N_critic'] = 6
    P['alpha_c1'] = 1e-4
    P['alpha_c2'] = 1e-4
    P['gamma_d'] = 0.01
    P['Q_adp'] = 5.0
    P['R_adp'] = 1.0
    P['M_replay'] = 100
    P['u_bar'] = 50.0                   # ADP term bound (Nm)
    P['ell0'] = 10.0
    P['Wc_max'] = 10.0
    P['replay_tol'] = 1e-6

    # ---- scheduler (Section III-B) ----
    P['m0'] = 45.0                      # Nm margin floor
    P['p_sched'] = 2.0                  # throttle exponent

    # ---- CBF-QP safety filter (Section III-C) ----
    P['alpha_h'] = 4.0
    P['rho_delta'] = 1e4
    P['rho_env'] = 1e8                  # fallback weighting only; hard rows
    P['ke1'] = 6.0
    P['ke2'] = 0.01
    P['eps_h'] = 8.0                    # actuator/discretization reserve (Nm)
    P['eps_g'] = 2.0                    # Nm gating threshold
    P['g_min'] = 0.05                   # learning floor

    # ---- implementation limits ----
    P['u_nom_cap'] = 400.0              # nominal torque sanity bound (Nm)
    P['qp_warmup'] = True
    P['qp_algorithm'] = 'interior-point-convex'
    P['qp_max_iter'] = 200
    P['qp_optimality_tol'] = 1e-9
    P['qp_step_tol'] = 1e-12
    P['qp_residual_tol'] = 1e-7
    P['qp_box_guard'] = 1e-9
    P['enforce_deadline'] = False
    P['force_overrun_cycles'] = 0
    P['overrun_start'] = 12.0

    # ---- morphing actuator dynamics (C8) ----
    P['tau_m'] = 0.0                    # s, first-order lag (0 = ideal)
    P['v_rate_max'] = math.inf          # deg/s^2 slew limit
    P['morph_model'] = 'linear'         # 'linear'|'saturating'|'hysteretic'
    P['hyst_sign'] = 1.0

    # ---- simulation ----
    P['step'] = 0.005
    P['T_end'] = 20.0
    P['tau_ff'] = 0.4                   # s, command-governor filter constant
    P['x0'] = np.array([5 * DTR, 5 * DTR, 2 * DTR, 0.0, 0.0, 0.0])

    # ---- mode switches (set by runner for ablation/baselines) ----
    P['use_scheduler'] = True
    P['use_qp'] = True
    P['use_gating'] = True
    P['use_observer'] = True
    P['use_adp'] = False                # optional diagnostic only
    P['sched_mode'] = 'margin'          # 'margin' | 'rg'
    P['use_aw'] = False                 # B5: back-calculation anti-windup
    P['Tt_aw'] = 0.5
    return P


def copy_params(P):
    """MATLAB value-semantics struct copy: arrays copied, scalars immutable."""
    Q = {}
    for k, v in P.items():
        Q[k] = v.copy() if isinstance(v, np.ndarray) else v
    return Q