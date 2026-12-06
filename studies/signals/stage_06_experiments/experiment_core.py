"""Small exact box planner, sliding joint moments, and controlled market laws."""
from collections import deque
from pathlib import Path
from itertools import product
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stage_03_baseline'))
from stationary_baseline import EmpiricalMoments, Moments


class RollingMoments(EmpiricalMoments):
    def __init__(self, states, assets, return_bound, capacity=None):
        super().__init__(states, assets, return_bound)
        if capacity is not None and capacity < 1:
            raise ValueError('Positive capacity required.')
        self.capacity = capacity
        self.buffer = deque()

    def observe(self, state, returns, next_state):
        r = np.asarray(returns, dtype=float).reshape(-1)
        super().observe(state, r, next_state)
        if self.capacity is None:
            return
        self.buffer.append((state, r.copy(), next_state))
        if len(self.buffer) > self.capacity:
            z, old, j = self.buffer.popleft()
            self.count[z] -= 1
            self.edge_count[z, j] -= 1
            self.sum_return[z] -= old
            self.sum_second[z] -= np.outer(old, old)
            self.sum_joint[z, j] -= old
            if self.count[z] == 0:
                self.sum_return[z] = 0
                self.sum_second[z] = 0
                self.sum_joint[z] = 0


def box_best(linear, quadratic, limit):
    """Exact active-face enumeration for batches of 1D/2D concave quadratics."""
    k, d = linear.shape
    if d == 1:
        return np.clip(linear/(2*quadratic[:, :, 0]), -limit, limit)
    if d != 2:
        raise NotImplementedError('Pilot solver supports one or two assets.')
    best, value = np.zeros((k, d)), np.full(k, -np.inf)
    for face in product((-1, 0, 1), repeat=d):
        face = np.array(face)
        free, fixed = np.flatnonzero(face == 0), np.flatnonzero(face != 0)
        x = np.broadcast_to(face*limit, (k, d)).astype(float).copy()
        if len(free) == 2:
            x = np.linalg.solve(2*quadratic, linear[..., None])[..., 0]
        elif len(free) == 1:
            i = free[0]
            x[:, i] = (linear[:, i]-2*np.sum(quadratic[:, i, fixed]*x[:, fixed], axis=1))/(2*quadratic[:, i, i])
        valid = (np.abs(x) <= limit+1e-12).all(axis=1)
        score = np.sum(linear*x, axis=1)-np.einsum('zi,zij,zj->z', x, quadratic, x)
        improve = valid & (score > value)
        best[improve], value[improve] = x[improve], score[improve]
    if not np.isfinite(value).all():
        raise ArithmeticError('No feasible face found.')
    return np.clip(best, -limit, limit)


def plan(theta, horizon, phi, limit, myopic=False):
    a = np.zeros(len(theta.p))
    u = np.zeros((horizon, *theta.mean.shape))
    cov, c = theta.covariance, theta.centered_joint
    for t in reversed(range(horizon)):
        hedge = 0 if myopic else np.einsum('zjd,j->zd', c, a)
        u[t] = box_best(theta.mean-2*phi*hedge, phi*cov, limit)
        a = np.einsum('zd,zd->z', theta.mean, u[t])+theta.p@a
    return u


def score(theta, u, phi, limit, oracle):
    a = np.zeros(len(theta.p))
    gamma = 0.
    cov, c = theta.covariance, theta.centered_joint
    for t in reversed(range(len(u))):
        linear = theta.mean-2*phi*np.einsum('zjd,j->zd', c, a)
        br = box_best(linear, phi*cov, limit)
        delta = br-u[t]
        grad = linear-2*phi*np.einsum('zij,zj->zi', cov, u[t])
        gain = np.sum(grad*delta, axis=1)-phi*np.einsum('zi,zij,zj->z', delta, cov, delta)
        gamma = max(gamma, float(gain.max()))
        a = np.einsum('zd,zd->z', theta.mean, u[t])+theta.p@a
    delta = u-oracle
    tracking = phi*np.einsum('tzi,zij,tzj->tz', delta, cov, delta).max()
    return gamma, float(tracking)


def market(scenario, n, mandates):
    d = 2 if scenario == 'two_asset_shift' else 1
    p = np.array([[.8,.15,.05],[.1,.8,.1],[.05,.15,.8]])
    level = 1.
    innovation = np.array([.20, .16][:d])
    if scenario in ('abrupt', 'two_asset_shift'):
        level = 1. if n < mandates//2 else -1.
    elif scenario == 'recurrent':
        level = 1. if (n//64)%2 == 0 else -1.
        if level < 0:
            p = .75*p+.25*np.ones((3,3))/3
            innovation *= .8
    elif scenario == 'smooth':
        level = np.cos(2*np.pi*n/mandates)
    base = np.array([[.05,.03],[0.,-.02],[-.04,.01]])[:, :d]*level
    signal = np.array([[-.03,.02],[0.,-.02],[.03,0.]])[:, :d]
    edge = base[:,None,:]+signal[None,:,:]-(p@signal)[:,None,:]
    joint = p[:,:,None]*edge
    mean = joint.sum(axis=1)
    second = np.einsum('zj,zji,zjk->zik', p, edge, edge)+np.diag(innovation**2)[None]
    theta = Moments(p, mean, second, joint)
    return theta, edge, innovation


def stress_law(epsilon, kappa=.5, persistence=.95, fraction=.8, sigma=.04):
    p, q = persistence, 1-persistence
    mean = kappa*sigma
    delta = fraction*sigma/np.sqrt(p*q)
    edge = np.array([[mean-q*delta,mean+p*delta],[mean+p*delta,mean-q*delta]])
    a = sigma*np.sqrt(1-fraction**2)
    if abs(epsilon) > a/2:
        raise ValueError('Outside the lower-bound probability class.')
    transition = np.array([[p,q],[q,p]])
    shifts = np.array([epsilon,-epsilon])
    mu = mean+shifts
    joint = transition*(edge+shifts[:,None])
    second = sigma*sigma-epsilon*epsilon+mu*mu
    return Moments(transition,mu[:,None],second[:,None,None],joint[:,:,None]), a
