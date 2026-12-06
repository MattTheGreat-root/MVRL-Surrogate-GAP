"""Streaming empirical joint moments and a gated scalar backward planner.

Only completed transitions enter the estimator. The moments support d assets;
the executable planner intentionally supports one asset on [-limit, limit].
The general-convex-action theorem does not imply a general solver here.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Moments:
    p: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    joint: np.ndarray  # [current state, next state, asset]

    @property
    def covariance(self):
        return self.second - np.einsum('zi,zj->zij', self.mean, self.mean)

    @property
    def centered_joint(self):
        return self.joint - self.p[:, :, None] * self.mean[:, None, :]


class EmpiricalMoments:
    def __init__(self, states, assets, return_bound):
        if states < 1 or assets < 1 or return_bound <= 0:
            raise ValueError('Positive dimensions and return bound required.')
        self.states, self.assets, self.return_bound = states, assets, return_bound
        self.count = np.zeros(states, dtype=np.int64)
        self.edge_count = np.zeros((states, states), dtype=np.int64)
        self.sum_return = np.zeros((states, assets))
        self.sum_second = np.zeros((states, assets, assets))
        self.sum_joint = np.zeros((states, states, assets))

    def observe(self, state, returns, next_state):
        r = np.asarray(returns, dtype=float).reshape(-1)
        if r.shape != (self.assets,) or not np.isfinite(r).all():
            raise ValueError('Invalid return vector.')
        if not 0 <= state < self.states or not 0 <= next_state < self.states:
            raise ValueError('Invalid state.')
        if np.linalg.norm(r) > self.return_bound + 1e-12:
            raise ValueError('Observed return exceeds the declared model bound.')
        self.count[state] += 1
        self.edge_count[state, next_state] += 1
        self.sum_return[state] += r
        self.sum_second[state] += np.outer(r, r)
        self.sum_joint[state, next_state] += r

    def snapshot(self):
        # No-visit rows are the valid point law R=0, next state=0.
        denominator = np.maximum(self.count, 1)
        p = self.edge_count / denominator[:, None]
        p[self.count == 0, 0] = 1.
        return Moments(p, self.sum_return / denominator[:, None],
                       self.sum_second / denominator[:, None, None],
                       self.sum_joint / denominator[:, None, None])

    def ready(self, covariance_floor):
        if covariance_floor <= 0:
            raise ValueError('A positive known covariance lower bound is required.')
        return bool(np.linalg.eigvalsh(self.snapshot().covariance).min()
                    >= covariance_floor / 2)


def distance(theta, fitted, return_bound):
    terms = np.abs(theta.p - fitted.p).sum(axis=1)
    terms += np.linalg.norm(theta.mean - fitted.mean, axis=1) / return_bound
    terms += np.linalg.norm(theta.second - fitted.second, ord=2, axis=(1, 2)) / return_bound**2
    terms += np.linalg.norm(theta.joint - fitted.joint, axis=2).sum(axis=1) / return_bound
    return float(terms.max())


def scalar_plan(theta, horizon, phi, limit, risk_free=1.):
    if theta.mean.shape[1] != 1:
        raise NotImplementedError('The pilot planner supports one asset only.')
    if horizon < 1 or phi <= 0 or limit < 0 or risk_free <= 0:
        raise ValueError('Invalid planning parameters.')
    variance = theta.covariance[:, 0, 0]
    if np.any(variance <= 0):
        raise ValueError('Use the covariance gate before planning.')
    h = risk_free ** np.arange(horizon - 1, -1, -1)
    mean, c = theta.mean[:, 0], theta.centered_joint[:, :, 0]
    u = np.empty((horizon, len(mean)))
    a = np.zeros(len(mean))
    for t in reversed(range(horizon)):
        center = (mean - 2*phi*(c @ a)) / (2*phi*h[t]*variance)
        u[t] = np.clip(center, -limit, limit)
        a = h[t]*mean*u[t] + theta.p @ a
    return u


def deploy(estimator, horizon, phi, limit, covariance_floor, risk_free=1.):
    if not estimator.ready(covariance_floor):
        return np.zeros((horizon, estimator.states)), False
    return scalar_plan(estimator.snapshot(), horizon, phi, limit, risk_free), True


def scalar_score(theta, policy, phi, limit, risk_free=1., oracle=None):
    """Oracle-only evaluation, never supplied to the learning estimator."""
    horizon = len(policy)
    h = risk_free ** np.arange(horizon - 1, -1, -1)
    mean = theta.mean[:, 0]
    variance = theta.covariance[:, 0, 0]
    c = theta.centered_joint[:, :, 0]
    a = np.zeros(len(mean))
    gamma = 0.
    for t in reversed(range(horizon)):
        linear = h[t]*mean - 2*phi*h[t]*(c @ a)
        quadratic = phi*h[t]**2*variance
        br = np.clip(linear/(2*quadratic), -limit, limit)
        diff = br - policy[t]
        gain = (linear-2*quadratic*policy[t])*diff - quadratic*diff**2
        gamma = max(gamma, float(gain.max()))
        a = h[t]*mean*policy[t] + theta.p @ a
    if oracle is None:
        oracle = scalar_plan(theta, horizon, phi, limit, risk_free)
    tracking = float(phi*np.max(h[:, None]**2*variance[None, :]*(policy-oracle)**2))
    return gamma, tracking


def synthetic_market():
    p = np.array([[.80, .15, .05], [.10, .80, .10], [.05, .15, .80]])
    base_mean = np.array([.05, .00, -.04])
    edge_signal = np.array([-.03, 0., .03])
    edge_mean = base_mean[:, None] + edge_signal[None, :] - (p @ edge_signal)[:, None]
    innovation = .20
    mean = (p * edge_mean).sum(axis=1)
    second = (p*(edge_mean**2 + innovation**2)).sum(axis=1)
    theta = Moments(p, mean[:, None], second[:, None, None], (p*edge_mean)[:, :, None])
    return theta, edge_mean, innovation
