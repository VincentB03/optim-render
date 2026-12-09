![First-order methods on f(x, y) = x² + 10y²](gd.gif)

# optim-render

Trajectories of several optimization methods on f(x, y) = x² + 10y², starting from (2.5, 1.5), over 100 iterations.

Each figure has two panels. On the left, the trajectories over the level sets of f: the white circle is the starting point, the black star the minimum, and the feasible set, when there is one, is shaded blue. On the right, f(x_k) − f* against k, on a log scale. Each method keeps the same color in every figure.

```bash
pip install -r requirements.txt
python plot.py   # writes gd, newton_mm and projected, as .png and .gif

pip install -r requirements-dev.txt
pytest
```

## Code

- `functions.py`: test problems. A `Problem` holds f, its gradient and Hessian, the Lipschitz constant L of the gradient, the minimizer and minimum, the plotting box, and optionally a projection onto a feasible set with the constrained minimizer. Two problems: `quadratic` (x² + 10y², with the constraint x + y ≥ 1) and `rosenbrock` (a = 1, b = 100).
- `methods.py`: the methods. Each returns the array of iterates.
- `plot.py`: figures and GIFs. A `Run` is a trajectory with drawing options (dashed, drawn below, projection segments, majorizer).
- `tests/`: derivatives against finite differences, KKT conditions, projection, MM decrease, Newton on the quadratic.

Some functions are stubs that raise `NotImplementedError`; their tests are marked xfail until they are written. Until `lipschitz_majorant` is written, `newton_mm.gif` is drawn without the majorizer.

## First-order methods

Top image (`gd.gif`): gradient descent, heavy-ball momentum and Nesterov (β = 0.9) share the step 0.02. Adam uses 0.1: its step is a distance per coordinate, and at 0.02 it would not reach the minimum in 100 iterations.

## Newton and majorization-minimization

![Newton and MM](newton_mm.gif)

Newton reaches the minimum in one iteration, because f is quadratic. MM minimizes, at each step, the majorizer g(x | x_k) = f(x_k) + ∇f(x_k)·(x − x_k) + L/2 ‖x − x_k‖², with L = 20: this is gradient descent with step 1/L, and the dashed red line (GD with step 1/L) runs exactly over the pink one (MM). The GIF draws the level sets of g(· | x_k) around the current MM iterate, and its minimizer.

## Projected gradient

![Projected gradient on x + y ≥ 1](projected.gif)

Constraint x + y ≥ 1. The hollow star is the unconstrained minimum, the filled star the constrained one, (10/11, 1/11). The dotted segments go from x_k − η∇f(x_k) to its projection; they are at most 0.05 long, so the inset magnifies the box around the constrained minimum.
