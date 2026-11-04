import numpy as np

def lr_range_finder(X, y, w0, a, b, n_steps):
    """
    Sweep learning rate from 10**a to 10**b over n_steps full-batch GD updates
    on a linear regression model (no bias). Return the list of MSE losses after
    each update.
    """
    losses = []
    denom = n_steps - 1

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    w0 = np.array(w0, dtype=float)

    n = X.shape[0]

    if n_steps == 1:
        denom = 1

    for i in range(n_steps):
        lr = 10 ** (a + (b - a)*i / denom)

        grad = (2 / n) * X.T @ (X @ w0 - y)
        w0 = w0 - lr * grad

        loss = float(np.linalg.norm(X @ w0 - y)**2 / n)
        losses.append(loss)

    return losses