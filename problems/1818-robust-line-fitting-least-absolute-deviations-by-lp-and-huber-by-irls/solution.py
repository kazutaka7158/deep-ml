import numpy as np
from scipy.optimize import linprog

def lad_fit(X, y):
    N = X.shape[0]
    D = X.shape[1]

    neg_term = -np.eye(N)

    # Linear program to minimize sum of N variation e
    ## constant is a vector [0, ..., 0, 1, ..., 1] s.t [w1, ..., wD, e1, ..., eN]
    constant = np.concatenate([np.zeros(D), np.ones(N)])

    ## Inequation with A*v <= b
    A_top = np.hstack([-X, neg_term])
    b_top = -y

    A_bottom = np.hstack([X, neg_term])
    b_bottom = y

    A_ub = np.vstack([A_top, A_bottom])
    b_ub = np.concatenate([b_top, b_bottom])

    ## Bound of variations: w unbounded, e > 0
    bounds = [(None, None)] * D + [(0, None)] * N

    v = linprog(c=constant, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    res = v.x

    return np.array(res[:D])

def huber_fit(X, y, delta, n_iter):
    # Huber loss by Iteratively Reweighted Least Squares
    # Ordinary least-square solution
    w = np.linalg.pinv(X @ X.T) @ y
    w = w.T @ X

    for _ in range(n_iter):
        r = y - X @ w
        s = np.array([min(1.0, delta/np.abs(r_n)) for r_n in r.flatten()])
        s = np.diag(s)

        w = np.linalg.pinv(X.T @ s @ X) @ X.T @ s @ y
    return w
