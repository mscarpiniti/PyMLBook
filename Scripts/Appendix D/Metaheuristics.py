# -*- coding: utf-8 -*-
"""
This example compares the metaheuristic optimization methods on the two-dimensional
Rastrigin function, a highly multimodal benchmark containing many local minima.
Random search, simulated annealing, the genetic algorithm, and particle swarm
optimization are evaluated on the same search domain to illustrate their
different exploration and exploitation strategies and their ability to approach
the known global minimum.

Created on Mon Jul 27 16:20:14 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt


"""
This function implements uniform random search for a bounded optimization problem.
Candidate solutions are sampled independently throughout the feasible region and
the best solution encountered is retained, providing a simple derivative-free
baseline against which more structured metaheuristic methods can be compared.
"""
def random_search(objective, bounds, n_iter=5000, seed=None):
    """Minimize an objective inside box constraints."""
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)

    lower = bounds[:, 0]
    upper = bounds[:, 1]

    best_x = rng.uniform(lower, upper)
    best_value = float(objective(best_x))
    history = [best_value]

    for _ in range(n_iter):
        candidate = rng.uniform(lower, upper)
        value = float(objective(candidate))

        if value < best_value:
            best_x = candidate.copy()
            best_value = value

        history.append(best_value)

    return best_x, best_value, np.asarray(history)


"""
This function implements simulated annealing using Gaussian perturbations of the
current solution. Worsening moves may be accepted with a temperature-dependent
probability, allowing the algorithm to explore different regions of the search
space initially and become progressively more selective as the temperature decreases.
"""
def simulated_annealing(
    objective,
    bounds,
    n_iter=5000,
    initial_temp=1.0,
    cooling=0.995,
    step_scale=0.10,
    seed=None,
):
    """Minimize an objective by simulated annealing."""

    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)

    lower = bounds[:, 0]
    upper = bounds[:, 1]
    width = upper - lower

    current_x = rng.uniform(lower, upper)
    current_value = float(objective(current_x))

    best_x = current_x.copy()
    best_value = current_value
    history = [best_value]
    temperature = float(initial_temp)

    for _ in range(n_iter):
        step = rng.normal(0.0, step_scale * width)
        candidate = np.clip(current_x + step, lower, upper)
        candidate_value = float(objective(candidate))

        delta = candidate_value - current_value
        accept = delta <= 0

        if not accept:
            accept = rng.random() < np.exp(-delta / temperature)

        if accept:
            current_x = candidate
            current_value = candidate_value

            if current_value < best_value:
                best_x = current_x.copy()
                best_value = current_value

        history.append(best_value)
        temperature = max(cooling * temperature, 1e-12)

    return best_x, best_value, np.asarray(history)


"""
This function implements a continuous Tabu Search strategy for box-constrained
minimization.
"""
def tabu_search(
    objective,
    bounds,
    n_iter=1000,
    n_neighbors=None,
    tabu_tenure=7,
    step_scale=0.10,
    step_decay=0.5,
    stagnation_limit=50,
    min_step_scale=1e-4,
    diversification_interval=250,
    initial_x=None,
    seed=None,
):
    """Continuous Tabu Search for box-constrained minimization."""

    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)

    lower = bounds[:, 0]
    upper = bounds[:, 1]

    if np.any(upper <= lower):
        raise ValueError(
            "Each upper bound must exceed its lower bound."
        )

    dimension = len(bounds)
    width = upper - lower

    if n_neighbors is None:
        n_neighbors = 2 * dimension

    if initial_x is None:
        current_x = rng.uniform(lower, upper)
    else:
        current_x = np.asarray(
            initial_x,
            dtype=float,
        ).copy()

    current_value = float(objective(current_x))

    best_x = current_x.copy()
    best_value = current_value
    history = [best_value]

    # The dictionary maps a move attribute to the
    # iteration at which its tabu status expires.
    tabu_until = {}

    step = step_scale * width
    minimum_step = min_step_scale * width

    local_stagnation = 0
    global_stagnation = 0

    for iteration in range(1, n_iter + 1):

        moves = []
        attributes = []

        # Coordinate moves.
        for coordinate in range(dimension):
            for direction in (-1, 1):
                move = np.zeros(dimension)
                move[coordinate] = (
                    direction * step[coordinate]
                )

                moves.append(move)
                attributes.append(
                    (coordinate, direction)
                )

        # Additional random directions.
        extra_neighbors = max(
            0,
            n_neighbors - len(moves),
        )

        if extra_neighbors > 0:
            random_moves = rng.normal(
                size=(extra_neighbors, dimension)
            )

            norms = np.linalg.norm(
                random_moves,
                axis=1,
                keepdims=True,
            )
            norms[norms == 0.0] = 1.0

            random_moves = random_moves / norms
            random_moves = random_moves * step

            for move in random_moves:
                normalized_move = move / step

                coordinate = int(
                    np.argmax(
                        np.abs(normalized_move)
                    )
                )

                direction = (
                    1 if move[coordinate] >= 0
                    else -1
                )

                moves.append(move)
                attributes.append(
                    (coordinate, direction)
                )

        # Optionally use only a subset of coordinate moves.
        if n_neighbors < len(moves):
            selected = rng.choice(
                len(moves),
                size=n_neighbors,
                replace=False,
            )

            moves = [moves[i] for i in selected]
            attributes = [
                attributes[i] for i in selected
            ]

        candidates = []

        for move, attribute in zip(
            moves,
            attributes,
        ):
            candidate_x = np.clip(
                current_x + move,
                lower,
                upper,
            )

            if np.array_equal(
                candidate_x,
                current_x,
            ):
                continue

            candidate_value = float(
                objective(candidate_x)
            )

            if np.isfinite(candidate_value):
                candidates.append(
                    (
                        candidate_value,
                        candidate_x,
                        attribute,
                    )
                )

        if not candidates:
            break

        candidates.sort(
            key=lambda candidate: candidate[0]
        )

        selected_candidate = None

        for (
            candidate_value,
            candidate_x,
            attribute,
        ) in candidates:

            is_tabu = (
                tabu_until.get(attribute, 0)
                >= iteration
            )

            # Aspiration criterion.
            aspiration = (
                candidate_value < best_value
            )

            if not is_tabu or aspiration:
                selected_candidate = (
                    candidate_value,
                    candidate_x,
                    attribute,
                )
                break

        # Prevent premature termination if all
        # candidates happen to be tabu.
        if selected_candidate is None:
            selected_candidate = candidates[0]

        (
            current_value,
            current_x,
            selected_attribute,
        ) = selected_candidate

        coordinate, direction = selected_attribute

        # Forbid the reverse of the accepted move.
        reverse_move = (
            coordinate,
            -direction,
        )

        tabu_until[reverse_move] = (
            iteration + tabu_tenure
        )

        # Remove expired tabu entries.
        tabu_until = {
            move: expiry
            for move, expiry in tabu_until.items()
            if expiry >= iteration
        }

        if current_value < best_value:
            best_x = current_x.copy()
            best_value = current_value

            local_stagnation = 0
            global_stagnation = 0
        else:
            local_stagnation += 1
            global_stagnation += 1

        history.append(best_value)

        # Intensification with a smaller neighborhood.
        if local_stagnation >= stagnation_limit:
            step = np.maximum(
                step_decay * step,
                minimum_step,
            )

            local_stagnation = 0
            tabu_until.clear()

        # Diversification through a random restart.
        if (
            diversification_interval is not None
            and global_stagnation
            >= diversification_interval
        ):
            current_x = rng.uniform(
                lower,
                upper,
            )
            current_value = float(
                objective(current_x)
            )

            step = step_scale * width
            local_stagnation = 0
            global_stagnation = 0
            tabu_until.clear()

            if current_value < best_value:
                best_x = current_x.copy()
                best_value = current_value
                history[-1] = best_value

    return (
        best_x,
        best_value,
        np.asarray(history),
    )



"""
This function implements a genetic algorithm for continuous box-constrained
optimization using real-valued chromosomes. A population of candidate solutions
evolves through tournament selection, arithmetic crossover, Gaussian mutation,
and elitism, illustrating how evolutionary search combines exploration of the
search space with exploitation of high-quality solutions.
"""
def genetic_algorithm(
    objective,
    bounds,
    population_size=40,
    generations=200,
    tournament_size=3,
    mutation_rate=0.10,
    mutation_scale=0.05,
    elite_size=2,
    seed=None,
):
    """Real-coded genetic algorithm for box-constrained minimization."""

    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)

    lower = bounds[:, 0]
    upper = bounds[:, 1]
    width = upper - lower
    dimension = len(bounds)

    population = rng.uniform(
        lower, upper, size=(population_size, dimension)
    )

    def evaluate(pop):
        return np.asarray([objective(x) for x in pop], dtype=float)

    def select_parent(values):
        indices = rng.integers(0, population_size, size=tournament_size)
        return population[indices[np.argmin(values[indices])]]

    values = evaluate(population)
    history = []

    for _ in range(generations):
        order = np.argsort(values)
        elites = population[order[:elite_size]].copy()
        offspring = []

        while len(offspring) < population_size - elite_size:
            parent_1 = select_parent(values)
            parent_2 = select_parent(values)

            alpha = rng.random(dimension)
            child = alpha * parent_1 + (1.0 - alpha) * parent_2

            mask = rng.random(dimension) < mutation_rate
            noise = rng.normal(0.0, mutation_scale * width)
            child[mask] += noise[mask]
            child = np.clip(child, lower, upper)
            offspring.append(child)

        population = np.vstack((elites, np.asarray(offspring)))
        values = evaluate(population)
        history.append(float(np.min(values)))

    best_index = int(np.argmin(values))
    return (
        population[best_index].copy(),
        float(values[best_index]),
        np.asarray(history),
    )


"""
This example implements Particle Swarm Optimization for continuous bounded problems.
Each particle updates its velocity and position according to its own best solution
and the best solution discovered by the swarm, illustrating the interaction
between individual experience, collective information, and inertial motion.
"""
def particle_swarm(
    objective,
    bounds,
    n_particles=30,
    n_iter=200,
    inertia=0.7,
    cognitive=1.5,
    social=1.5,
    seed=None,
):
    """Particle swarm optimizer for box-constrained problems."""
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)

    lower = bounds[:, 0]
    upper = bounds[:, 1]
    width = upper - lower
    dimension = len(bounds)

    positions = rng.uniform(
        lower, upper, size=(n_particles, dimension)
    )
    velocities = rng.uniform(
        -0.1 * width,
        0.1 * width,
        size=(n_particles, dimension),
    )

    values = np.asarray([objective(x) for x in positions])
    personal_best = positions.copy()
    personal_values = values.copy()

    best_index = int(np.argmin(personal_values))
    global_best = personal_best[best_index].copy()
    global_value = float(personal_values[best_index])
    history = [global_value]

    for _ in range(n_iter):
        r1 = rng.random((n_particles, dimension))
        r2 = rng.random((n_particles, dimension))

        velocities = (
            inertia * velocities
            + cognitive * r1 * (personal_best - positions)
            + social * r2 * (global_best - positions)
        )

        positions = np.clip(positions + velocities, lower, upper)
        values = np.asarray([objective(x) for x in positions])

        improved = values < personal_values
        personal_best[improved] = positions[improved]
        personal_values[improved] = values[improved]

        best_index = int(np.argmin(personal_values))
        if personal_values[best_index] < global_value:
            global_best = personal_best[best_index].copy()
            global_value = float(personal_values[best_index])

        history.append(global_value)

    return global_best, global_value, np.asarray(history)



def plot_objective_2d(
    objective,
    bounds,
    solutions=None,
    n_points=250,
    n_levels=40,
):
    """Plot a 2-D objective function and the solutions found."""

    bounds = np.asarray(bounds, dtype=float)

    if bounds.shape != (2, 2):
        raise ValueError(
            "plot_objective_2d requires exactly two variables."
        )

    x1 = np.linspace(
        bounds[0, 0],
        bounds[0, 1],
        n_points,
    )
    x2 = np.linspace(
        bounds[1, 0],
        bounds[1, 1],
        n_points,
    )

    X1, X2 = np.meshgrid(x1, x2)

    points = np.column_stack(
        (X1.ravel(), X2.ravel())
    )

    values = np.asarray(
        [objective(point) for point in points],
        dtype=float,
    ).reshape(X1.shape)

    plt.figure(figsize=(8, 6))

    contour = plt.contourf(
        X1,
        X2,
        values,
        levels=n_levels,
    )

    plt.contour(
        X1,
        X2,
        values,
        levels=n_levels,
        linewidths=0.4,
    )

    plt.colorbar(
        contour,
        label="Objective value",
    )

    if solutions is not None:
        for name, result in solutions.items():

            # result may be x or (x, objective_value)
            if isinstance(result, tuple):
                solution = np.asarray(
                    result[0],
                    dtype=float,
                )
                value = float(result[1])
            else:
                solution = np.asarray(
                    result,
                    dtype=float,
                )
                value = float(objective(solution))

            plt.scatter(
                solution[0],
                solution[1],
                s=70,
                edgecolors="black",
                label=f"{name}: {value:.3g}",
            )

        plt.legend()

    plt.xlabel(r"$x_1$")
    plt.ylabel(r"$x_2$")
    plt.title("Objective function and best solutions")
    plt.tight_layout()



def plot_convergence(
    histories,
    logarithmic=True,
):
    """Plot the best-so-far objective values."""

    plt.figure(figsize=(8, 5))

    for name, history in histories.items():
        history = np.asarray(
            history,
            dtype=float,
        )

        iterations = np.arange(history.size)

        if logarithmic:
            safe_history = np.maximum(
                history,
                np.finfo(float).tiny,
            )

            plt.semilogy(
                iterations,
                safe_history,
                label=name,
            )
        else:
            plt.plot(
                iterations,
                history,
                label=name,
            )

    plt.xlabel("Iteration")
    plt.ylabel("Best objective value")
    plt.title("Convergence histories")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()



def rastrigin(x):
    x = np.asarray(x, dtype=float)
    return 10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x))



bounds = [(-5.12, 5.12), (-5.12, 5.12)]

methods = {
    "Random search": lambda: random_search(
        rastrigin,
        bounds,
        n_iter=20000,
        seed=1,
    ),
    "Simulated annealing": lambda: simulated_annealing(
        rastrigin,
        bounds,
        n_iter=10000,
        initial_temp=10.0,
        cooling=0.999,
        step_scale=0.05,
        seed=1,
    ),
    "Tabu search": lambda: tabu_search(
        rastrigin,
        bounds,
        n_iter=10000,
        n_neighbors=20,
        tabu_tenure=7,
        step_scale=0.10,
        stagnation_limit=35,
        diversification_interval=220,
        seed=1,
    ),
    "Genetic algorithm": lambda: genetic_algorithm(
        rastrigin,
        bounds,
        population_size=50,
        generations=250,
        seed=1,
    ),
    "Particle swarm": lambda: particle_swarm(
        rastrigin,
        bounds,
        n_particles=40,
        n_iter=100,
        seed=1,
    ),
}

solutions = {}
histories = {}

for name, run in methods.items():
    best_x, best_value, history = run()

    solutions[name] = (
        best_x,
        best_value,
    )
    histories[name] = history

    print(
        f"{name:20s}: "
        f"f(x) = {best_value:.6f}, "
        f"x = {best_x}"
    )

plot_objective_2d(
    objective=rastrigin,
    bounds=bounds,
    solutions=solutions,
)

plot_convergence(
    histories=histories,
    logarithmic=True,
)

plt.show()
