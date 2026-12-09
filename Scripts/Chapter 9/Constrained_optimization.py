# -*- coding: utf-8 -*-
"""
This example considers the minimization of a quadratic objective subject to a 
linear equality constraint. The problem illustrates how Lagrange multipliers and
related constrained-optimization methods enforce feasibility while locating the
point that minimizes the original objective.

Created on Fri Jul 24 14:27:01 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np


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



def equality_qp(matrix, linear_term,
                constraint_matrix, constraint_vector):
    """Solve an equality-constrained convex quadratic program."""
    q = np.asarray(matrix, dtype=float)
    c = np.asarray(linear_term, dtype=float)
    a = np.asarray(constraint_matrix, dtype=float)
    b = np.asarray(constraint_vector, dtype=float)

    zeros = np.zeros((a.shape[0], a.shape[0]))
    kkt = np.block([[q, a.T],
                    [a, zeros]])
    rhs = np.concatenate([-c, b])
    solution = np.linalg.solve(kkt, rhs)

    n = q.shape[0]
    return solution[:n], solution[n:]



def project_box(x, lower, upper):
    return np.clip(x, lower, upper)



def projected_gradient(fun, grad, projection, x0,
                       step_size=0.1,
                       max_iter=1000, tol=1e-8):
    """Projected gradient descent for a convex feasible set."""
    x = projection(np.asarray(x0, dtype=float))
    history = [fun(x)]

    for _ in range(max_iter):
        x_new = projection(x - step_size * grad(x))
        history.append(fun(x_new))

        if np.linalg.norm(x_new - x) <= tol * (1.0 + np.linalg.norm(x)):
            x = x_new
            break
        x = x_new

    return x, np.asarray(history)



# projection = lambda x: project_box(
#     x,
#     lower=np.zeros_like(x),
#     upper=np.ones_like(x)
# )



def quadratic_penalty(fun, grad,
                      equality, equality_jacobian,
                      inequality, inequality_jacobian,
                      x0, rho0=1.0, rho_growth=10.0,
                      outer_iter=6, inner_iter=2000,
                      step_size=0.01):
    """Quadratic penalty for h(x)=0 and g(x)<=0."""
    x = np.asarray(x0, dtype=float).copy()
    rho = rho0

    for _ in range(outer_iter):
        def penalized(z):
            h = equality(z)
            g = inequality(z)
            positive = np.maximum(g, 0.0)
            return fun(z) + 0.5 * rho * (
                np.dot(h, h) + np.dot(positive, positive)
            )

        def penalized_grad(z):
            h = equality(z)
            g = inequality(z)
            positive = np.maximum(g, 0.0)
            return (
                grad(z)
                + rho * equality_jacobian(z).T @ h
                + rho * inequality_jacobian(z).T @ positive
            )

        x, _ = gradient_descent(
            penalized, penalized_grad, x,
            learning_rate=step_size,
            max_iter=inner_iter, tol=1e-9
        )
        rho *= rho_growth

    return x



def augmented_lagrangian_equality(
        fun, grad, equality, equality_jacobian, x0,
        rho=10.0, outer_iter=20,
        inner_iter=1000, step_size=0.01,
        tol=1e-8):
    """Augmented Lagrangian method for equality constraints."""
    x = np.asarray(x0, dtype=float).copy()
    multiplier = np.zeros_like(equality(x), dtype=float)

    for _ in range(outer_iter):
        def augmented(z):
            h = equality(z)
            return (
                fun(z)
                + np.dot(multiplier, h)
                + 0.5 * rho * np.dot(h, h)
            )

        def augmented_grad(z):
            h = equality(z)
            return (
                grad(z)
                + equality_jacobian(z).T
                  @ (multiplier + rho * h)
            )

        x, _ = gradient_descent(
            augmented, augmented_grad, x,
            learning_rate=step_size,
            max_iter=inner_iter, tol=1e-10
        )

        residual = equality(x)
        multiplier = multiplier + rho * residual
        if np.linalg.norm(residual) <= tol:
            break

    return x, multiplier



def objective(x):
    return (x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2


def objective_gradient(x):
    return 2.0 * (x - np.array([2.0, 2.0]))


def equality(x):
    return np.array([x[0] + x[1] - 1.0])


def equality_jacobian(x):
    return np.array([[1.0, 1.0]])


solution, multiplier = augmented_lagrangian_equality(
    objective,
    objective_gradient,
    equality,
    equality_jacobian,
    x0=np.zeros(2),
    rho=5.0,
    step_size=0.02
)

print(solution)       # approximately [0.5, 0.5]
print(equality(solution))
