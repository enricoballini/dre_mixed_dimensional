import itertools

import numpy as np



def monomials(n_vars, degree):
    return [
        combo
        for d in range(1, degree + 1)
        for combo in itertools.combinations_with_replacement(range(n_vars), d)
    ]


class Library:
    def __init__(self, x_train, degree):
        self.mean = x_train.mean(axis=0)
        self.std = np.maximum(x_train.std(axis=0), 1e-12)
        self.degree = degree
        terms = monomials(x_train.shape[-1], degree)
        self.groups = [
            np.array([t for t in terms if len(t) == d]) for d in range(1, degree + 1)
        ]
        self.n_terms = 1 + len(terms)

    def __call__(self, x, xp=np):
        x = (x - xp.asarray(self.mean, dtype=x.dtype)) / xp.asarray(self.std, dtype=x.dtype)
        columns = [xp.ones(x.shape[:-1] + (1,), dtype=x.dtype)]
        for idx in self.groups:
            column = x[..., idx[:, 0]]
            for m in range(1, idx.shape[1]):
                column = column * x[..., idx[:, m]]
            columns.append(column)
        return xp.concatenate(columns, axis=-1)


class LeastSquares:
    def __init__(self, theta, y):
        theta = np.asarray(theta, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.n_samples = theta.shape[0]
        self.scale = np.sqrt((theta**2).mean(axis=0))
        self.scale[self.scale == 0] = 1.0
        theta /= self.scale
        self.gram = theta.T @ theta
        self.rhs = theta.T @ y
        self.y_rms = np.sqrt((y**2).mean(axis=0))

    def stlsq(self, threshold, ridge, max_iter=20):
        n_terms, n_out = self.rhs.shape
        gram = self.gram.copy()
        gram[np.diag_indices_from(gram)] += ridge * self.n_samples
        coef = np.linalg.solve(gram, self.rhs)
        del gram
        for j in range(n_out):
            active = np.ones(n_terms, dtype=bool)
            for _ in range(max_iter):
                new_active = active & (np.abs(coef[:, j]) >= threshold * self.y_rms[j])
                if (new_active == active).all():
                    break
                active = new_active
                coef[:, j] = self._solve(active, j, ridge)
        return coef / self.scale[:, None]

    def _solve(self, active, j, ridge):
        c = np.zeros(self.rhs.shape[0])
        if active.any():
            gram = self.gram[np.ix_(active, active)]
            gram[np.diag_indices_from(gram)] += ridge * self.n_samples
            c[active] = np.linalg.solve(gram, self.rhs[active, j])
        return c
