import numpy as np

ROT = np.array([[0.0, -1.0], [1.0, 0.0]])


def pair_geometry(q):
    d = q[:, None, :] - q[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", d, d)
    np.fill_diagonal(r2, 1.0)
    return d, np.sqrt(r2)


def hessian(q, m):
    n = len(m)
    d, r = pair_geometry(q)
    u = d / r[..., None]
    c = np.outer(m, m) / r**3
    np.fill_diagonal(c, 0.0)
    blocks = c[..., None, None] * (np.eye(2) - 3.0 * u[..., :, None] * u[..., None, :])
    idx = np.arange(n)
    blocks[idx, idx] = -blocks.sum(axis=1)
    return blocks.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)


def center(q, m):
    return q - (m @ q) / m.sum()


def rotation_generator(n):
    return np.kron(np.eye(n), ROT)
