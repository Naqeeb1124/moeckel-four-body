from dataclasses import dataclass

import numpy as np

from .potential import ROT, hessian, rotation_generator


def scaled_hessian(q, m):
    s = 1.0 / np.repeat(np.sqrt(m), 2)
    return s[:, None] * hessian(q, m) * s[None, :] + np.eye(2 * len(m))


def symmetry_vectors(q, m):
    n = len(m)
    s = np.repeat(np.sqrt(m), 2)
    tx = np.tile([1.0, 0.0], n) * s
    ty = np.tile([0.0, 1.0], n) * s
    y = q.reshape(-1) * s
    jy = (q @ ROT.T).reshape(-1) * s
    v = np.stack([tx, ty, y, jy], axis=1)
    return v / np.linalg.norm(v, axis=0)


def shape_basis(q, m):
    v = symmetry_vectors(q, m)
    full, _ = np.linalg.qr(v, mode="complete")
    return full[:, 4:]


@dataclass
class Reduced:
    d: np.ndarray
    j: np.ndarray
    basis: np.ndarray
    symmetry_defect: float


def reduce(q, m):
    n = len(m)
    dfull = scaled_hessian(q, m)
    v = symmetry_vectors(q, m)
    expected = np.array([1.0, 1.0, 3.0, 0.0])
    defect = float(np.max(np.abs(dfull @ v - v * expected)))
    w = shape_basis(q, m)
    d = w.T @ dfull @ w
    j = w.T @ rotation_generator(n) @ w
    return Reduced(0.5 * (d + d.T), 0.5 * (j - j.T), w, defect)


def hamiltonian_matrix(red):
    k2 = red.d.shape[0]
    return np.block([[np.zeros((k2, k2)), np.eye(k2)], [red.d, -2.0 * red.j]])


