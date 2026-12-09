import numpy as np
import pytest

from nsga2.algorithm import environmental_selection, nsga2
from nsga2.individual import Individual
from nsga2.operators import polynomial_mutation, simulated_binary_crossover
from problems.toy_problem import toy_objectives


def test_operators_stay_inside_bounds():
    bounds = [(0.0, 1.0), (-2.0, 2.0)]
    rng = np.random.default_rng(3)
    for _ in range(50):
        first, second = simulated_binary_crossover([0.0, -2.0], [1.0, 2.0], bounds, rng, probability=1.0)
        for child in (first, second, polynomial_mutation(first, bounds, rng, probability=1.0)):
            assert all(lower <= value <= upper for value, (lower, upper) in zip(child, bounds))


def test_environmental_selection_returns_exact_population_size():
    population = [Individual([i], [float(i), float(10 - i)]) for i in range(10)]
    selected = environmental_selection(population, 5)
    assert len(selected) == 5
    assert all(individual.rank == 0 for individual in selected)


def test_algorithm_runs_and_seed_reproduces_result():
    first = nsga2(toy_objectives, 1, 2, [(-1.0, 3.0)], population_size=20, generations=5, seed=11)
    second = nsga2(toy_objectives, 1, 2, [(-1.0, 3.0)], population_size=20, generations=5, seed=11)
    assert len(first.population) == 20
    assert len(first.history) == 6
    assert [ind.variables for ind in first.population] == [ind.variables for ind in second.population]
    assert len(first.first_front) > 0


@pytest.mark.parametrize('values', [[], [1.0], [1.0, 2.0, 3.0], [float('nan'), 0.0], [0.0, float('inf')]])
def test_invalid_objective_vectors_are_rejected(values):
    with pytest.raises(ValueError):
        nsga2(lambda x: values, 1, 2, [(0.0, 1.0)], population_size=4, generations=0, seed=1)


@pytest.mark.parametrize('options', [{'crossover_probability': -0.1}, {'mutation_probability': 1.1}, {'crossover_eta': -1}, {'mutation_eta': float('inf')}])
def test_invalid_operator_settings_are_rejected(options):
    with pytest.raises(ValueError):
        nsga2(toy_objectives, 1, 2, [(0.0, 1.0)], population_size=4, generations=0, **options)


def test_odd_population_size_and_three_objectives():
    result = nsga2(lambda x: [x[0] ** 2, (x[0] - 1) ** 2, (x[0] - 0.5) ** 2], 1, 3, [(0.0, 1.0)], population_size=9, generations=3, seed=5)
    assert len(result.population) == 9
    assert len(result.history) == 4
    assert all(len(ind.objectives) == 3 for ind in result.population)
