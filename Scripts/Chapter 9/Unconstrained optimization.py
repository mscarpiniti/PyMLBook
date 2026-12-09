# -*- coding: utf-8 -*-
"""
This script implements several techniques for unconstrained optimization and
compares them on the Rosenbrock-function.

Created on Fri Jul 24 14:22:24 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np

"""
It implements the Armijo backtracking line-search procedure for selecting a
suitable step length along a descent direction. Starting from an initial trial
value, the step size is progressively reduced until a sufficient decrease of the
objective function is obtained, illustrating a practical alternative to using a f
ixed learning rate.
"""
def backtracking_line_search(fun, grad, x, direction,
                             mu0=1.0,
                             contraction=0.5,
                             c1=1e-4):
    """Return a step satisfying the Armijo condition."""
    g = grad(x)
    slope = np.dot(g, direction)
    if slope >= 0:
        raise ValueError("direction must be a descent direction")

    mu = mu0
    fx = fun(x)
    while fun(x + mu * direction) > fx + c1 * mu * slope:
        mu *= contraction
        if mu < 1e-16:
            break
    return mu



"""
It implements the classical gradient-descent algorithm for smooth
unconstrained optimization. Starting from an initial parameter vector, the
solution is iteratively moved in the direction opposite to the gradient until a
convergence criterion is satisfied, illustrating the fundamental first-order
optimization mechanism underlying many machine-learning algorithms.
"""
def gradient_descent(fun, grad, x0, learning_rate=0.1,
                     max_iter=1000, tol=1e-8,
                     use_line_search=False):
    """Minimize a differentiable function by gradient descent."""
    x = np.asarray(x0, dtype=float).copy()
    history = [fun(x)]

    for _ in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) <= tol:
            break

        direction = -g
        if use_line_search:
            step = backtracking_line_search(fun, grad, x, direction)
        else:
            step = learning_rate

        x_new = x + step * direction
        history.append(fun(x_new))

        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new

    return x, np.asarray(history)


"""
It implements mini-batch stochastic gradient descent for objectives
expressed as sums over training observations. At each epoch, the data are
randomly permuted and the parameters are updated using gradients evaluated on
small subsets of samples, illustrating the compromise between the stability of
full-batch gradient descent and the low computational cost of stochastic updates.
"""
def mini_batch_sgd(batch_gradient, x0, n_samples,
                   learning_rate=0.01, batch_size=32,
                   epochs=100, random_state=0):
    """Mini-batch SGD with reshuffling at every epoch."""
    rng = np.random.default_rng(random_state)
    x = np.asarray(x0, dtype=float).copy()

    for _ in range(epochs):
        indices = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch = indices[start:start + batch_size]
            x -= learning_rate * batch_gradient(x, batch)

    return x



def momentum_descent(fun, grad, x0, learning_rate=0.01,
                     alpha=0.9, max_iter=1000,
                     tol=1e-8, nesterov=False):
    """Gradient descent with classical or Nesterov momentum."""
    x = np.asarray(x0, dtype=float).copy()
    velocity = np.zeros_like(x)
    history = [fun(x)]

    for _ in range(max_iter):
        point = x + alpha * velocity if nesterov else x
        g = grad(point)
        velocity = alpha * velocity - learning_rate * g
        x_new = x + velocity
        history.append(fun(x_new))

        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new

    return x, np.asarray(history)




def adagrad(fun, grad, x0, learning_rate=0.1,
            max_iter=1000, tol=1e-8, epsilon=1e-8):
    x = np.asarray(x0, dtype=float).copy()
    accumulator = np.zeros_like(x)
    history = [fun(x)]

    for _ in range(max_iter):
        g = grad(x)
        accumulator += g * g
        x_new = x - learning_rate * g / (np.sqrt(accumulator) + epsilon)
        history.append(fun(x_new))
        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new
    return x, np.asarray(history)



def rmsprop(fun, grad, x0, learning_rate=0.01,
            beta=0.9, max_iter=1000,
            tol=1e-8, epsilon=1e-8):
    x = np.asarray(x0, dtype=float).copy()
    second_moment = np.zeros_like(x)
    history = [fun(x)]

    for _ in range(max_iter):
        g = grad(x)
        second_moment = beta * second_moment + (1.0 - beta) * g * g
        x_new = x - learning_rate * g / (np.sqrt(second_moment) + epsilon)
        history.append(fun(x_new))
        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new
    return x, np.asarray(history)



def adam(fun, grad, x0, learning_rate=0.01,
         beta1=0.9, beta2=0.999,
         max_iter=1000, tol=1e-8, epsilon=1e-8):
    x = np.asarray(x0, dtype=float).copy()
    first_moment = np.zeros_like(x)
    second_moment = np.zeros_like(x)
    history = [fun(x)]

    for k in range(1, max_iter + 1):
        g = grad(x)
        first_moment = beta1 * first_moment + (1.0 - beta1) * g
        second_moment = beta2 * second_moment + (1.0 - beta2) * g * g
        m_hat = first_moment / (1.0 - beta1 ** k)
        v_hat = second_moment / (1.0 - beta2 ** k)
        x_new = x - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        history.append(fun(x_new))

        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new

    return x, np.asarray(history)



"""
It illustrates the use of curvature information in numerical optimization.
Newton's method constructs its search direction from the Hessian, while quasi-Newton
methods such as BFGS approximate curvature from successive parameter and gradient
changes, reducing the need for explicit second-order derivatives.
"""
def newton_method(fun, grad, hessian, x0,
                  max_iter=100, tol=1e-10,
                  damping=1e-8):
    """Damped Newton method with Armijo backtracking."""
    x = np.asarray(x0, dtype=float).copy()
    history = [fun(x)]

    for _ in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) <= tol:
            break

        h = hessian(x) + damping * np.eye(x.size)
        try:
            direction = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            direction = -g

        if np.dot(g, direction) >= 0:
            direction = -g

        step = backtracking_line_search(fun, grad, x, direction)
        x_new = x + step * direction
        history.append(fun(x_new))

        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new

    return x, np.asarray(history)




def bfgs(fun, grad, x0, max_iter=500, tol=1e-8):
    """BFGS using an inverse-Hessian approximation."""
    x = np.asarray(x0, dtype=float).copy()
    inverse_hessian = np.eye(x.size)
    g = grad(x)
    history = [fun(x)]

    for _ in range(max_iter):
        if np.linalg.norm(g) <= tol:
            break

        direction = -inverse_hessian @ g
        if np.dot(g, direction) >= 0:
            direction = -g
            inverse_hessian = np.eye(x.size)

        step = backtracking_line_search(fun, grad, x, direction)
        x_new = x + step * direction
        g_new = grad(x_new)

        s = x_new - x
        y = g_new - g
        ys = np.dot(y, s)

        if ys > 1e-12:
            rho = 1.0 / ys
            identity = np.eye(x.size)
            left = identity - rho * np.outer(s, y)
            inverse_hessian = (
                left @ inverse_hessian @ left.T
                + rho * np.outer(s, s)
            )
        else:
            inverse_hessian = np.eye(x.size)

        x, g = x_new, g_new
        history.append(fun(x))

    return x, np.asarray(history)



"""
It illustrates the conjugate-gradient method for minimizing a quadratic objective
associated with a symmetric positive-definite system. Successive search directions
are constructed to be conjugate with respect to the quadratic form, allowing
efficient optimization using only matrix--vector products.
"""
def conjugate_gradient(matrix, vector, x0=None,
                       tol=1e-10, max_iter=None):
    """Solve A x = b for a symmetric positive-definite A."""
    matrix = np.asarray(matrix, dtype=float)
    vector = np.asarray(vector, dtype=float)
    n = vector.size
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()

    if max_iter is None:
        max_iter = n

    residual = vector - matrix @ x
    direction = residual.copy()
    residual_norm_sq = np.dot(residual, residual)

    for _ in range(max_iter):
        product = matrix @ direction
        denominator = np.dot(direction, product)
        if denominator <= 0:
            raise ValueError("matrix must be symmetric positive definite")

        alpha = residual_norm_sq / denominator
        x += alpha * direction
        residual -= alpha * product
        new_norm_sq = np.dot(residual, residual)

        if np.sqrt(new_norm_sq) <= tol:
            break

        beta = new_norm_sq / residual_norm_sq
        direction = residual + beta * direction
        residual_norm_sq = new_norm_sq

    return x


def soft_threshold(z, threshold):
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0.0)


"""
It illustrates proximal-gradient optimization for an objective containing a
smooth loss and an (\ell_1) regularization term. A conventional gradient step is
followed by the soft-thresholding operator, allowing the algorithm to handle the
nonsmooth regularizer while naturally promoting sparse solutions with exactly
zero coefficients.
"""
def proximal_gradient(grad_smooth, x0, regularization,
                      step_size, max_iter=1000, tol=1e-8):
    """Minimize f(x) + regularization * ||x||_1."""
    x = np.asarray(x0, dtype=float).copy()

    for _ in range(max_iter):
        candidate = x - step_size * grad_smooth(x)
        x_new = soft_threshold(
            candidate, step_size * regularization
        )

        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new

    return x


def fixed_point(mapping, x0, max_iter=1000, tol=1e-10):
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(max_iter):
        x_new = np.asarray(mapping(x), dtype=float)
        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            return x_new
        x = x_new
    return x


"""
This example uses the Rosenbrock function as a benchmark for comparing
optimization strategies on a narrow, curved loss landscape. The experiment
illustrates why ordinary gradient descent can converge slowly on poorly
conditioned problems and how curvature-aware or adaptive methods can follow
more effective optimization trajectories.
"""
def rosenbrock(x):
    return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_gradient(x):
    return np.array([
        -2.0 * (1.0 - x[0])
        - 400.0 * x[0] * (x[1] - x[0] ** 2),
        200.0 * (x[1] - x[0] ** 2)
    ])


def rosenbrock_hessian(x):
    return np.array([
        [2.0 - 400.0 * x[1] + 1200.0 * x[0] ** 2,
         -400.0 * x[0]],
        [-400.0 * x[0], 200.0]
    ])


# Comparisons on Rosenbrock problem

x0 = np.array([-1.2, 1.0])

x_gd, _ = gradient_descent(
    rosenbrock, rosenbrock_gradient, x0,
    max_iter=20000, use_line_search=True
)
x_adam, _ = adam(
    rosenbrock, rosenbrock_gradient, x0,
    learning_rate=0.01, max_iter=20000
)
x_newton, _ = newton_method(
    rosenbrock, rosenbrock_gradient,
    rosenbrock_hessian, x0
)
x_bfgs, _ = bfgs(
    rosenbrock, rosenbrock_gradient, x0
)

print("Gradient descent:", x_gd)
print("Adam:", x_adam)
print("Newton:", x_newton)
print("BFGS:", x_bfgs)
