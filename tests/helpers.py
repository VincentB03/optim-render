"""Shared test tools: stub marker, problem parameters, finite differences."""

import numpy as np
import pytest

from functions import PROBLEMS

# Problems whose f, grad and hess are still stubs. Remove a name once written:
# its tests then run normally.
STUBBED = {"rosenbrock"}

# A test on a stub fails with NotImplementedError: count it as an expected
# failure. Any other error (a wrong formula) still fails the test.
STUB = pytest.mark.xfail(raises=NotImplementedError, reason="stub not written yet")


def problem_params(problems=None):
    # One pytest parameter per problem, named after it, marked xfail while stubbed.
    problems = PROBLEMS.values() if problems is None else problems
    return [
        pytest.param(p, id=p.name, marks=STUB if p.name in STUBBED else ())
        for p in problems
    ]


def sample_points(problem, n=8, seed=0):
    # n points drawn uniformly in the plotting box.
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(*problem.xlim, n), rng.uniform(*problem.ylim, n)])


def numerical_grad(f, p, h=1e-5):
    # Central differences: (f(p + h e_i) - f(p - h e_i)) / 2h.
    e = np.eye(2)
    return np.array([(f(p + h * e[i]) - f(p - h * e[i])) / (2 * h) for i in range(2)])


def numerical_hess(grad, p, h=1e-5):
    # Central differences of the gradient, one column per direction.
    e = np.eye(2)
    return np.column_stack([(grad(p + h * e[i]) - grad(p - h * e[i])) / (2 * h) for i in range(2)])
