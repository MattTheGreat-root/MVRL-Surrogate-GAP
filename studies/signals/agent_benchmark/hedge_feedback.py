"""Per-holding feedback for a price-taking agent with a fixed continuation.

The last dimension indexes feasible exposures. Other dimensions index realized
payoff pairs for the reading actually obtained. Supply returns in decimal units.
"""
import numpy as np

def local_reward_curve(current_return, continuation_payoff, mean_return,
                       risk_aversion, exposures, *, center_return_news=False):
    """Estimate the local objective in bp when type-specific means coincide.

    Centering the linear return term additionally assumes that the conditional
    return mean given the observed reading equals mean_return. Excludes a
    continuation-only constant shared by all holdings.
    """
    x, y, m = np.broadcast_arrays(current_return, continuation_payoff, mean_return)
    exposures = np.asarray(exposures)
    cross_product = (x-m)*y
    reward = 10000*((x-2*risk_aversion*cross_product)[...,None]*exposures
                    - risk_aversion*(x-m)[...,None]**2*exposures**2)
    if center_return_news:
        reward -= 10000*(x-m)[...,None]*exposures
    return reward

def realized_score_curve(current_return, continuation_payoff, mean_return,
                         mean_continuation, risk_aversion, exposures):
    """Score the historical pooled-centered quadratic mandate in objective bp."""
    x, y, m, tail = np.broadcast_arrays(current_return, continuation_payoff,
                                        mean_return, mean_continuation)
    a=np.asarray(exposures)
    return 10000*(a*x[...,None]-risk_aversion*(a*(x-m)[...,None]+(y-tail)[...,None])**2)
