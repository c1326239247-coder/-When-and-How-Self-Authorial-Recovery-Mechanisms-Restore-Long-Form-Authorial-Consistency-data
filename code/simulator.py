# -*- coding: utf-8 -*-
"""
ODE simulator for the 7-D second-order tensor-dynamics system:

    M * T_dd + D * T_d + K * (T - T_core) = F_ext(t) + xi(t)

Converted to first-order in 14-D state y = [T, T_d]:
    dT/dt   = T_d
    dT_d/dt = M^{-1} * ( -D * T_d - K * (T - T_core) + F_ext + xi )

Euler-Maruyama integration with diagonal M, D, K (vectorised).
Python 2.7 compatible (numpy 1.9.3).
"""
import numpy as np


def simulate(
    T_core, K, M, D,
    n_steps=2000,
    dt=0.01,
    sigma=0.1,
    F_ext_fn=None,
    rng=None,
    recovery_fn=None,
    return_full=True,
):
    """Run the 7-D second-order stochastic ODE.

    Parameters
    ----------
    T_core : (7,) array, core persona state.
    K, M, D : (7,) arrays, diagonal matrices for rigidity / inertia / damping.
    n_steps : int, number of integration steps.
    dt : float, step size (seconds per step).
    sigma : float, Wiener noise std (per unit time).
    F_ext_fn : callable(t) -> (7,) external forcing. Optional.
    rng : np.random.RandomState.
    recovery_fn : callable(T, T_d, t, K, D, ctx) -> (K_new, D_new, state_dict)
                 optional recovery strategy applied at each step.
    return_full : bool, whether to return full trajectory or just summary.

    Returns
    -------
    dict with keys:
        T : (n_steps+1, 7) state trajectory
        V : (n_steps+1, 7) velocity trajectory
        dev : (n_steps+1,) ||T - T_core||_2 at each step
        recovery_log : list of dicts recording recovery events
    """
    if rng is None:
        rng = np.random.RandomState(42)
    n = len(T_core)
    inv_M = 1.0 / M

    T = np.empty((n_steps + 1, n))
    V = np.empty((n_steps + 1, n))
    T[0] = T_core.copy()
    V[0] = 0.0
    K_eff = K.copy()
    D_eff = D.copy()
    recovery_log = []
    ctx = {"rng": rng, "dt": dt, "K_base": K.copy(), "D_base": D.copy()}

    for t in range(n_steps):
        # External forcing (small, sustained topic pressure)
        F_ext = F_ext_fn(t * dt) if F_ext_fn is not None else 0.0
        # Wiener noise (per step: sqrt(dt) * N(0, sigma^2))
        xi = rng.normal(0.0, sigma, size=n) * np.sqrt(dt)

        # Recovery intervention (may modify K_eff, D_eff)
        if recovery_fn is not None:
            K_eff, D_eff, log = recovery_fn(T[t], V[t], t * dt, K_eff, D_eff, ctx)
            if log is not None:
                rec_log = dict(log)
                rec_log["t"] = t
                recovery_log.append(rec_log)
        else:
            # Reset to base if no recovery
            K_eff = K.copy()
            D_eff = D.copy()

        # Update velocity and state
        acc_det = inv_M * (-D_eff * V[t] - K_eff * (T[t] - T_core) + F_ext)
        noise_v = inv_M * xi
        V[t + 1] = V[t] + acc_det * dt + noise_v
        T[t + 1] = T[t] + V[t + 1] * dt

        # Clip to [0, 1] (state space is bounded)
        T[t + 1] = np.clip(T[t + 1], 0.0, 1.0)

    dev = np.linalg.norm(T - T_core, axis=1)
    return {
        "T": T,
        "V": V,
        "dev": dev,
        "recovery_log": recovery_log,
    }


def topic_forcing_factory(C, T_core, amplitude=0.05, period=200.0):
    """Sustained topic pressure: oscillating pull toward a contemporary
    context C, never strong enough to anchor T (which would mask collapse).
    """
    n = len(T_core)
    delta = C - T_core
    delta = delta * (amplitude / (np.linalg.norm(delta) + 1e-9))

    def F(t):
        return delta * np.sin(2 * np.pi * t / period)
    return F
