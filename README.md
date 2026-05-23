# Convex Solver

An educational implementation of convex optimisation algorithms, built as part of a course on convex optimisation.

The project implements core numerical optimisation techniques from scratch, including automatic differentiation, gradient descent, Newton's method, barrier methods, and interior-point LP solvers.

## Project Structure

```
├── requirements.txt
└── src/
    ├── hw7/                    # Homework 7: Unconstrained Optimisation
    │   ├── calculus.py         # Simple automatic differentiation (autograd) engine
    │   ├── calculustest.py     # Tests for the calculus engine
    │   ├── descent_methods.py  # Backtracking line search implementations
    │   ├── gradient_descent_example.py  # Example: gradient descent on Boyd 9.30 via autograd
    │   ├── newtons_method.py   # Newton's method with Sherman-Woodbury-Morrison (Boyd 9.30)
    │   └── regularised_least_squares.py  # Regularised least squares solver
    │
    └── hw8/                    # Homework 8: Linear Programming
        ├── centeringstep.py         # Centering step for the barrier method (Newton + backtracking)
        ├── lpsolverfeasiblestart.py # Interior-point LP solver with feasible start
        ├── generallpsolver.py       # General LP solver (two-phase: feasibility + optimisation)
        └── test_generallpsolver.py  # Tests for the LP solver
```

## Modules

### Automatic Differentiation (`hw7/calculus.py`)

A lightweight autograd engine that builds computation graphs and performs reverse-mode automatic differentiation. Supports:

- **Add** — elementwise addition
- **Mult** — scalar/single-element multiplication
- **ScalarMult** — multiplication by a scalar constant
- **Log** — natural logarithm
- **Project** — coordinate projection (extracts a single entry from a tensor)
- **Dot** — dot product

### Descent Methods (`hw7/descent_methods.py`)

Two backtracking line-search routines used by gradient descent and Newton's method.

### Newton's Method (`hw7/newtons_method.py`)

Solves Boyd *Convex Optimisation* problem 9.30 (minimisation with log-barrier) using Newton's method and the Sherman-Woodbury-Morrison formula to efficiently solve the Newton system when the Hessian has diagonal-plus-low-rank structure.

### Regularised Least Squares (`hw7/regularised_least_squares.py`)

Solves a regularised least-squares problem using banded matrix solvers and the Sherman-Woodbury-Morrison formula.

### LP Solver (`hw8/`)

A two-phase interior-point solver for linear programs of the form:

```
minimise   c^T x
subject to A x = b,  x ≥ 0
```

- **Phase I** — Finds a strictly feasible starting point via an auxiliary LP with an artificial variable. If the optimal artificial variable exceeds 1, the problem is declared infeasible.
- **Phase II** — Solves the original LP using a barrier method with a centering step computed via Newton's method and backtracking line search, solved with the `mu`-parametrised sequence of centering problems.

## Installation

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `pytest`, `matplotlib`, `cvxpy`.

## Running Tests

```bash
pytest src/hw8/test_generallpsolver.py -v
```

## Examples

### Newton's Method (Boyd 9.30)

```bash
python src/hw7/newtons_method.py
```

### LP Solver

```bash
python src/hw8/lpsolverfeasiblestart.py
```

### Gradient Descent via Autograd

```bash
python src/hw7/gradient_descent_example.py
```

## TODO

- [ ] **Detection of unbounded LPs** — The general LP solver (`generallpsolver.py`) currently detects infeasibility (Phase I optimal value > 1) but does not detect unbounded problems. When the primal is unbounded below, the barrier method may fail to converge or produce numerically unstable iterates. The solver should detect unboundedness (e.g., by checking whether the dual is infeasible or whether the objective decreases without bound) and return an appropriate indicator.
- [ ] Improve numerical stability for large-scale problems.
- [ ] Add support for inequality constraints beyond non-negativity.
- [ ] Expose solver parameters (tolerances, `mu`) in `LPSolver`.