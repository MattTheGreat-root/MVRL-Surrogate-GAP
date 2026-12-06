"""Finite matrix checks for the exact-entry example and the related noisy construction."""
import numpy as np
from scipy.optimize import linprog


def minimum_average_gap(matrices):
    """Minimize the mean of the four games' duality gaps over a common pair."""
    m, n = matrices[0].shape
    k = len(matrices)
    size = m + n + 2 * k
    inequalities = []
    for game, matrix in enumerate(matrices):
        # Each maximum over column responses gets an upper epigraph variable.
        for column in matrix.T:
            row = np.zeros(size)
            row[:m] = column
            row[m + n + 2 * game] = -1
            inequalities.append(row)
        # A second variable bounds the negative of the minimum over row responses.
        for action in matrix:
            row = np.zeros(size)
            row[m:m + n] = -action
            row[m + n + 2 * game + 1] = -1
            inequalities.append(row)
    simplex = np.zeros((2, size))
    simplex[0, :m] = 1
    simplex[1, m:m + n] = 1
    result = linprog(np.r_[np.zeros(m + n), np.full(2 * k, 1 / k)],
                     A_ub=inequalities, b_ub=np.zeros(len(inequalities)),
                     A_eq=simplex, b_eq=[1, 1],
                     bounds=[(0, 1)] * (m + n) + [(None, None)] * (2 * k))
    if not result.success:
        raise RuntimeError(result.message)
    return result.fun


def check_worlds(worlds, row_strategies, column_strategies, expected_gap):
    matrices = []
    for world, x, y in zip(worlds, row_strategies, column_strategies, strict=True):
        for sign in (-1, 1):
            matrix = 0.5 + sign * world
            matrices.append(matrix)
            np.testing.assert_allclose((x @ matrix).max() - (matrix @ y).min(), 0, atol=1e-14)
            # The displayed strategies have full support, so every equilibrium must equalize.
            for design in (matrix, matrix.T):
                equations = np.vstack([design[1:] - design[0], np.ones(design.shape[1])])
                assert np.linalg.matrix_rank(equations) == design.shape[1]
    np.testing.assert_allclose(minimum_average_gap(matrices), expected_gap)


def main():
    signs = np.array([[-1, -1, -1, 1], [-1, 1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1]])
    exact_worlds = [signs / 2, signs[[1, 0, 2, 3]] / 2]
    row = np.array([2, 1, 1, 1]) / 5
    column = np.array([1, 1, 1, 2]) / 5
    check_worlds(exact_worlds, [row, row[[1, 0, 2, 3]]], [column, column], 1 / 12)
    for hidden_bit, world in enumerate(exact_worlds):
        assert (np.abs(world) == 0.5).all()
        for sign in (-1, 1):
            # Two exact entries at the same date in column 2 identify the hidden bit.
            observed = 0.5 + sign * world[[0, 2], 1]
            assert int(observed[0] != observed[1]) == hidden_bit

    noisy = np.array([[0, 1, -1], [-1, 0, 2], [1, -2, 0]]) / 4
    perm = [1, 0, 2]
    strategy = np.array([2, 1, 1]) / 4
    check_worlds([noisy, noisy[perm][:, perm]], [strategy, strategy[perm]],
                 [strategy, strategy[perm]], 1 / 8)
    print("Verified both equilibrium families, mean-gap minima 1/12 and 1/8, and the two-entry identification.")


if __name__ == "__main__":
    main()
