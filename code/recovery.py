# -*- coding: utf-8 -*-
"""
Three recovery strategies applied at every ODE step:

  none        - no intervention; K and D stay at their base values.
  threshold   - proposed in the funding application: when ||T - T_core|| > eps,
                temporarily inflate K and D, then revert when state returns.
  learned     - online AR(1) predictor on the past trajectory. If the
                predicted next state is "bad" (predicted deviation > eps),
                snap back via the threshold rule. The predictor updates
                incrementally with exponential weighting on the last W
                observations.

Python 2.7 compatible (numpy 1.9.3).
"""
import numpy as np

EPS_COLLAPSE = 0.5   # deviation considered "collapsed"
EPS_RECOVER  = 0.25  # deviation considered "recovered" (half of collapse)
K_BOOST = 3.0        # K inflation factor during threshold recovery
D_BOOST = 2.0        # D inflation factor during threshold recovery


def none_recovery(T, V, t, K_eff, D_eff, ctx):
    """No recovery. K and D stay at base values."""
    K_base = ctx["K_base"]
    D_base = ctx["D_base"]
    return K_base, D_base, None


def threshold_recovery(T, V, t, K_eff, D_eff, ctx):
    """Inflate K and D whenever deviation exceeds eps. Reset to base once
    recovered below eps/2.
    """
    K_base = ctx["K_base"]
    D_base = ctx["D_base"]
    T_core = ctx["T_core"]
    eps = ctx.get("eps", EPS_COLLAPSE)
    eps_rec = ctx.get("eps_recover", EPS_RECOVER)
    dev = float(np.linalg.norm(T - T_core))

    if dev > eps:
        K_new = K_base * K_BOOST
        D_new = D_base * D_BOOST
        triggered = "enter"
    elif dev < eps_rec:
        K_new = K_base
        D_new = D_base
        triggered = "exit"
    else:
        K_new = K_eff
        D_new = D_eff
        triggered = None
    if triggered is None:
        return K_new, D_new, None
    return K_new, D_new, {"event": triggered, "dev": dev}


class LearnedPredictor(object):
    """Online diagonal AR(1): T_pred_d = a * T_d + b per axis, fit by
    exponentially-weighted least squares on a sliding window of W steps.
    """

    def __init__(self, n=7, window=100, forgetting=0.95):
        self.n = n
        self.window = window
        self.forgetting = forgetting
        self.a = np.ones(n)        # AR(1) slope per axis
        self.b = np.zeros(n)       # AR(1) intercept per axis
        self.buf_T = []            # ring buffer of past T values
        self.initialized = False

    def update(self, T):
        """Add a new observation, refit AR(1) parameters."""
        self.buf_T.append(T.copy())
        if len(self.buf_T) > self.window:
            self.buf_T.pop(0)
        if len(self.buf_T) < 5:
            return
        # Fit AR(1) per axis using exponentially weighted least squares
        buf = np.array(self.buf_T)
        w = np.array([self.forgetting ** (len(buf) - 1 - i)
                      for i in range(len(buf))])
        w = w / w.sum()
        for d in range(self.n):
            x = buf[:-1, d]
            y = buf[1:, d]
            wx = (w[1:] * x).sum()
            wy = (w[1:] * y).sum()
            wxx = (w[1:] * x * x).sum()
            wxy = (w[1:] * x * y).sum()
            denom = wxx - wx * wx + 1e-9
            self.a[d] = (wxy - wx * wy) / denom
            self.b[d] = wy - self.a[d] * wx
        self.initialized = True

    def predict(self, T):
        if not self.initialized:
            return T.copy()
        return self.a * T + self.b


def learned_recovery_factory(predictor):
    """Returns a recovery function that uses the predictor to anticipate
    collapse. If the predicted next state is bad, switch to threshold mode.
    """
    def recovery(T, V, t, K_eff, D_eff, ctx):
        K_base = ctx["K_base"]
        D_base = ctx["D_base"]
        T_core = ctx["T_core"]
        eps = ctx.get("eps", EPS_COLLAPSE)
        eps_rec = ctx.get("eps_recover", EPS_RECOVER)

        # Update predictor with current state
        predictor.update(T)
        # Predict next state (cheap: one matrix-vector op)
        T_pred = predictor.predict(T)
        dev_now = float(np.linalg.norm(T - T_core))
        dev_pred = float(np.linalg.norm(T_pred - T_core))

        # Trigger threshold rule if current OR predicted is bad
        in_collapse = dev_now > eps or dev_pred > eps
        if in_collapse:
            K_new = K_base * K_BOOST
            D_new = D_base * D_BOOST
            triggered = "enter_learned"
        elif dev_now < eps_rec:
            K_new = K_base
            D_new = D_base
            triggered = "exit_learned"
        else:
            K_new = K_eff
            D_new = D_eff
            triggered = None
        if triggered is None:
            return K_new, D_new, None
        return K_new, D_new, {
            "event": triggered,
            "dev": dev_now,
            "dev_pred": dev_pred,
        }
    return recovery


RECOVERY_STRATEGIES = {
    "none": none_recovery,
    "threshold": threshold_recovery,
    "learned": None,  # factory-built
}
