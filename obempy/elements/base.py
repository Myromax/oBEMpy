"""Helpers shared by the element classes."""

import numpy as np


def _flatten(vals):
    if isinstance(vals, (list, tuple)):
        for v in vals:
            yield from _flatten(v)
    else:
        yield vals


def tabulate(f, X, shape):
    """Evaluate the lambdified (nested) list function f at the points X (Nq, 2).

    Entries that are constants come back as Python scalars, so every entry
    is broadcast to Nq. Returns an array of shape (Nq, *shape).
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    nq = X.shape[0]
    cols = [np.broadcast_to(np.asarray(e, dtype=float), (nq,)) for e in _flatten(f(X[:, 0], X[:, 1]))]
    return np.stack(cols, axis=1).reshape(nq, *shape)
