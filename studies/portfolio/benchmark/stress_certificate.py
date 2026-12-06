"""Verify the cellwise audit envelope against corners and the column estimator by enumeration."""
from itertools import product

import numpy as np


def saddle_gap(matrix, x, y):
    return (x @ matrix).max() - (matrix @ y).min()


def audit_envelope(matrix, widths, x, y):
    objectives = []
    for i, k in np.ndindex(matrix.shape):
        coefficient = np.zeros_like(matrix)
        coefficient[:, k] += x
        coefficient[i, :] -= y
        objectives.append((coefficient * matrix + abs(coefficient) * widths).sum())
    return max(objectives)


def main():
    rng = np.random.default_rng(301126)
    for m, n in ((2, 2), (3, 2)):
        corners = np.array(list(product((-1, 1), repeat=m*n))).reshape(-1, m, n)
        for _ in range(24):
            matrix = rng.uniform(0.2, 0.8, size=(m, n))
            widths = rng.uniform(0.01, 0.15, size=(m, n))
            x = rng.dirichlet(np.ones(m))
            y = rng.dirichlet(np.ones(n))
            largest_gap = max(saddle_gap(trial, x, y) for trial in matrix + corners * widths)
            np.testing.assert_allclose(audit_envelope(matrix, widths, x, y), largest_gap)
            assert largest_gap <= saddle_gap(matrix, x, y) + 2 * widths.max() + 1e-12
            # All coordinates share the same outcome sign on a round. Average over sign and column.
            probes = []
            for k, sign in product(range(n), (-1, 1)):
                observation = np.zeros_like(matrix)
                observation[:, k] = n * (matrix[:, k] + sign * widths[:, k])
                probes.append(observation)
            np.testing.assert_allclose(np.mean(probes, axis=0), matrix)
            assert np.max(np.var(probes, axis=0)) <= n
    print("Verified 48 rectangle envelopes and complete-column observation laws.")


if __name__ == "__main__":
    main()
