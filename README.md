[![tests](https://github.com/VincentB03/optim-render/actions/workflows/tests.yml/badge.svg)](https://github.com/VincentB03/optim-render/actions/workflows/tests.yml)

# optim-render

Trajectories of optimization methods on problems in two variables: a quadratic, Rosenbrock's function, and a positive Poisson regression. Each figure comes as a PNG and a GIF, and states one lesson, in the sentence under its GIF.

Each figure has two panels. On the left, the trajectories over the level sets of f: the white circle is the starting point, the black star the minimum, and the feasible set, when there is one, is shaded blue. On the right, f(x_k) − f* against k, on a log scale. Gaps below 10⁻¹⁶ are drawn at 10⁻¹⁶, machine precision: when a curve reaches it, a grey dotted line marks that level. Each method keeps the same color in every figure.

```bash
pip install -r requirements.txt
python figures.py             # writes every figure, as .png and .gif
python figures.py projected   # only one (names: python figures.py --help)

pip install -r requirements-dev.txt
pytest
```

## Code

- `functions.py`: test problems. A `Problem` holds f, its gradient and Hessian, the plotting box, and when they exist the Lipschitz constant L of the gradient, the unconstrained minimizer and minimum, and a projection onto a feasible set with the constrained minimizer. Three problems: `quadratic` (x² + 10y², with the constraint x + y ≥ 1), `rosenbrock` (a = 1, b = 100) and `kl` (a Poisson regression on h ≥ 0, with its MM update and majorizer).
- `methods.py`: the methods. Each returns the array of iterates: gradient descent, momentum, Nesterov, Adam, Newton, damped Newton (Armijo backtracking), MM, projected gradient with a fixed step or with Armijo backtracking.
- `plot.py`: the plotting library (two-panel figures and GIFs). A `Run` is a trajectory with drawing options (dashed, drawn below, shade of its method's color, projection segments, majorizer). `animate(..., log_frames=n)` shows only about n iterations, spaced on a log scale, for long runs.
- `figures.py`: the figures of this README, one function per figure; its docstring states the lesson of the figure, the sentence under each GIF below.
- `tests/`: derivatives against finite differences, majorizers, KKT conditions, projections, monotone decrease of MM and of the backtracking methods, and every claim the figures and this README make about their runs (`test_figures.py`).

## Step size

![Gradient descent with four steps](step_size.gif)

Gradient descent converges if and only if η < 2/L = 0.1: below that bound, the larger step converges faster here even though it zigzags, and just above it the iterates diverge.

On x² + 10y², a gradient step multiplies x by 1 − 2η and y by 1 − 20η. With η = 0.05 = 1/L, y is 0 after one step, and x then shrinks by 0.9 per iteration. With η = 0.09, y changes sign at every iteration but shrinks by 0.8, and x by 0.82: the fastest of the four, with a gap of 1e-6 after 40 iterations. With η = 0.11, y is multiplied by −1.2: the iterates leave the box at k = 4, and their curve leaves the right panel through its top. The four runs are GD, in shades of its red, darker for larger steps.

## First-order methods

![First-order methods on f(x, y) = x² + 10y²](gd.gif)

With the same step, momentum and Nesterov get close to the minimum much sooner than gradient descent, but f no longer decreases at every iteration.

From (2.5, 1.5), over 100 iterations. Gradient descent, heavy-ball momentum and Nesterov (β = 0.9) share the step 0.02. Adam uses 0.1: its step is a distance per coordinate, and at 0.02 it would not reach the minimum in 100 iterations. f − f* gets below 10⁻² at k = 79 for GD, 40 for momentum and 25 for Nesterov; momentum and Nesterov overshoot the minimum and come back, so their curves go up and down, while GD's goes down at every iteration.

## Rosenbrock

### First-order methods and Newton

![First-order methods and Newton on Rosenbrock](rosenbrock.gif)

In the curved valley of Rosenbrock, gradient descent with a stable step is still far from the minimum after 3000 iterations, momentum, Nesterov and Adam get within 1e-8 of it in 2000 to 2700 iterations, and Newton reaches it in fewer than 10, after one step out of the box.

f(x, y) = (1 − x)² + 100 (y − x²)², from (−1.5, 2.0), over 3000 iterations. GD, momentum and Nesterov (β = 0.9) use η = 0.001, slightly above 2 / the largest Hessian eigenvalue at the start (0.00096); GD still decreases f at every iteration. Adam uses 0.02, Newton 1. What the figure shows:

- GD (the wide pale red line, drawn below the others because every method follows the valley) goes down the valley and around its bend, but stops short of the minimum: f − f* is still above 10⁻² at k = 3000.
- Momentum and Nesterov first bounce across the valley near the start, then follow it to the minimum, and get below 10⁻⁸ around k = 2000 (f is not monotone).
- Adam goes down the valley more slowly than them on this run, and gets below 10⁻⁸ around k = 2600.
- Newton's second iterate is out of the box, below it (its curve leaves the right panel through the top): the quadratic model at x₁ is a poor guide far from it. From x₃ on it stays in the box, and it reaches the minimum, to machine precision, at k = 7.

The GIF shows about 150 of the 3001 iterations, spaced on a log scale (`animate(..., log_frames=150)`): every frame draws all the iterations up to its own.

### Lipschitz MM against damped Newton

![Lipschitz MM against damped Newton on Rosenbrock](rosenbrock_mm.gif)

The Lipschitz majorizer must bound the curvature on the whole box, so with L = 5327 MM takes gradient steps of 1/5327 and after 3000 iterations has only brought f from 12.5 to 4.3, while damped Newton reaches the minimum in about 20 iterations.

With the Lipschitz majorizer, MM is gradient descent with step 1/L (see Newton and majorization-minimization, below). The gradient of Rosenbrock is not globally Lipschitz: L = 5327 is the largest Hessian eigenvalue on the box, reached at its corners (±2, −1), far from the path. Damped Newton takes the Newton direction and halves the step from 1 until the Armijo condition f(x + t d) ≤ f(x) + 10⁻⁴ t ∇f(x)·d holds; where the Hessian is not positive definite it would take −∇f instead, which never happens on this path. It reaches the minimum at k = 22, along the valley, without leaving the box. The GIF draws, at each frame, the minimizer of the majorizer at the current MM iterate (the pink cross); the level sets of the majorizer, drawn too, are circles of radius about ‖∇f‖/L, too small to see at this scale.

## Newton and majorization-minimization

![Newton and MM](newton_mm.gif)

Newton reaches the minimum of a quadratic in one step, and MM with the Lipschitz majorizer is exactly gradient descent with step 1/L.

Newton reaches the minimum in one iteration, because f is quadratic. MM minimizes, at each step, the majorizer g(x | x_k) = f(x_k) + ∇f(x_k)·(x − x_k) + L/2 ‖x − x_k‖², with L = 20: this is gradient descent with step 1/L, and the dashed red line (GD with step 1/L) runs exactly over the pink one (MM). The GIF draws the level sets of g(· | x_k) around the current MM iterate, and its minimizer.

## Projected gradient

![Projected gradient on x + y ≥ 1](projected.gif)

Projected gradient takes the gradient step, then projects it: its first step lands far outside the constraint and is brought back onto the boundary, and it reaches the constrained minimum in a few iterations, while gradient descent zigzags toward the unconstrained one.

Constraint x + y ≥ 1, step η = 0.09, from the feasible point (−0.5, 2.5). The hollow star is the unconstrained minimum, the filled star the constrained one, (10/11, 1/11). The dotted segments go from x_k − η∇f(x_k), the gradient step, to its projection x_{k+1}. The first gradient step lands at (−0.41, −2.0), the first point of GD, and its projection is 2.4 long. Then x_2 is inside the set, and x_3, x_4, … are on the boundary again. At the constrained minimum, the gradient step still leaves the set and the projection brings it back to the same point: the short segment drawn under the filled star.

## Positive Poisson regression: MM against projected gradient

![MM and projected gradient on a KL regression](kl.gif)

The multiplicative MM update keeps h > 0 for free, has no step to tune and decreases f at every iteration, but only approaches the active constraint h₂ = 0 geometrically, while projected gradient with backtracking lands on it exactly after 5 iterations and converges about three times faster here, at the price of an initial step to choose.

The problem: h ∈ R²₊, and f(h) = D_KL(v | Wh) = Σᵢ [vᵢ log(vᵢ / (Wh)ᵢ) − vᵢ + (Wh)ᵢ], with 0 log 0 = 0. The data are synthetic, with a fixed seed: W is 20 × 2 with entries uniform on [0.1, 1], and v ~ Poisson(W h_true) with h_true = (2, 0). The constraint h₂ ≥ 0 is active at the minimizer, (1.80, 0), where ∂f/∂h₂ = 1.89 > 0. That minimizer is computed once, by iterating MM until it stops moving, then setting to 0 the component MM drives to 0 (MM never reaches 0 exactly) and taking one more MM step, which solves the remaining problem in h₁ exactly.

Why MM is natural here. Each MM step multiplies h by a positive factor, (Wᵀ(v / Wh)) / (Wᵀ1), so h stays positive without any projection. That step is the exact minimizer of a majorizer of f (Jensen's inequality applied to −log (Wh)ᵢ, separable in h₁ and h₂), so there is no step size to choose. And since it minimizes a function that lies above f and touches it at h_k, f decreases at every iteration.

What the figure shows. Both methods start from (0.5, 2.5). The GIF draws, around the current MM iterate, the level sets of its majorizer (pink, dashed) and their minimizer, the next iterate (pink cross). MM goes down to the minimizer, and its h₂ tends to 0 by a constant factor per iteration: after 150 iterations it is about 3 × 10⁻¹³, never 0. Projected gradient (initial step 0.25, halved until the Armijo condition along the projection holds; the first step is accepted almost always) reaches h₂ = 0 exactly at k = 5 and stays there. From then on, its gradient steps go below the axis, out of the feasible set, and the projection brings them back onto it: the dotted vertical segments, for which the view extends below the box where f is drawn. It gets below 10⁻⁶ at k = 25, MM at k = 77. With an initial step of 1, it converges too, but its gradient steps land up to 1.9 below the axis.

## Note

This repository was built with the assistance of an AI.
