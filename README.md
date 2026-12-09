![First-order methods on f(x, y) = x² + 10y²](gd.gif)

# optim-render

Trajectories of several optimization methods on f(x, y) = x² + 10y², starting from (2.5, 1.5), over 100 iterations.

Each figure has two panels. On the left, the trajectories over the level sets of f: the white circle is the starting point, the black star the minimum, and the feasible set, when there is one, is shaded blue. On the right, f(x_k) − f* against k, on a log scale. Each method keeps the same color in every figure.

```bash
pip install -r requirements.txt
python plot.py   # writes gd, newton_mm and projected, as .png and .gif
```

## First-order methods

Top image (`gd.gif`): gradient descent (step 0.02), heavy-ball momentum and Nesterov (step 0.02, β = 0.9), Adam (step 0.1).

## Newton and majorization-minimization

![Newton and MM](newton_mm.gif)

Newton reaches the minimum in one iteration, because f is quadratic. MM minimizes, at each step, the majorizer f(x_k) + ∇f(x_k)·(x − x_k) + L/2 ‖x − x_k‖², with L = 20: this amounts to gradient descent with step 1/L.

## Projected gradient

![Projected gradient on x + y ≥ 1](projected.gif)

Constraint x + y ≥ 1. The constrained minimum is (10/11, 1/11).
