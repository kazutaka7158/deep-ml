import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """

    x = np.array(x, dtype=float)
    analytical_grad = np.array(analytical_grad, dtype=float)
    numerical_grad = np.array([])

    for i in range(len(x)):
        add_eps = x.copy()
        minus_eps = x.copy()
        add_eps[i] = add_eps[i] + epsilon
        minus_eps[i] = minus_eps[i] - epsilon

        calculation = (f(add_eps) - f(minus_eps)) / (2 * epsilon)
        numerical_grad = np.append(numerical_grad, calculation)

    # relative_error = np.linalg.norm(numerical_grad - analytical_grad)
    denom = np.linalg.norm(numerical_grad) + np.linalg.norm(analytical_grad)
    if denom == 0:
        relative_error = 0.0
    else:
        relative_error = np.linalg.norm(numerical_grad - analytical_grad) / denom

    return numerical_grad, relative_error
