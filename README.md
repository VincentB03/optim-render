# Optimization methods, step by step

A visual course on optimization, where every step of every method is drawn and animated.

[![tests](https://github.com/VincentB03/optim-render/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/VincentB03/optim-render/actions/workflows/tests.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-blue)](LICENSE-CONTENT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

<p align="center">
  <a href="#lesson-2-giving-the-iterates-a-memory"><img src="images/gd.gif" alt="Gradient descent, momentum, Nesterov and Adam on the same bowl: their paths on the left, their progress on the right"></a>
</p>

How does an algorithm find the lowest point of a function? This page is a short visual course: six lessons, seven animated figures, always in two dimensions, so that every step of every method can be drawn and followed by eye.

Each lesson adds one idea, made necessary by what the previous one could not do.

| Lesson | Question | Methods |
|---|---|---|
| [1. Gradient descent](#lesson-1-gradient-descent) | How far should we step? | Gradient descent |
| [2. Memory](#lesson-2-giving-the-iterates-a-memory) | Can past steps help the next one? | Momentum, Nesterov, Adam |
| [3. Models](#lesson-3-minimizing-a-model-instead) | Can we replace f by something easier? | Newton, majorization-minimization |
| [4. A curved valley](#lesson-4-a-curved-valley) | What breaks when the curvature changes? | All of the above, damped Newton |
| [5. Constraints](#lesson-5-staying-in-a-set) | What if some points are forbidden? | Projected gradient |
| [6. Positivity](#lesson-6-staying-positive) | Can a method respect a constraint by itself? | Multiplicative updates |

You need to know what a gradient and a Hessian are, nothing more.

## Run it yourself

The course can be read without running anything. To build the figures, you need Python 3.10 or later:

```bash
git clone https://github.com/VincentB03/optim-render.git
cd optim-render
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
python -m optim_render         # build every figure in images/ (about a minute)
python -m optim_render kl      # build only one
python -m optim_render --list  # list the figures
pytest                         # run the tests, which also check the numbers quoted below
```

## Repository layout

- [README.md](README.md): the course.
- [images/](images/): its figures, each as an animated GIF and a still PNG.
- [src/optim_render/](src/optim_render/): the functions (`problems.py`), the algorithms (`methods.py`), the drawing (`plot.py`) and the figures of the course (`figures.py`).
- [tests/](tests/): the tests of the code, and of the numbers the course quotes.
- [pyproject.toml](pyproject.toml): the dependencies and the settings of the tools.

## Before starting: how to read the figures

We look for the minimizer of a function f of two variables. A method starts from a point $x_0$ and builds a sequence $x_1, x_2, \ldots$ of points of the plane, the **iterates**. We write $f^\star$ for the minimum value of f.

Every figure shows the same run in two ways.

- **On the left, the path.** The thin grey lines are the level sets of f: along each of them, f is constant. The white circle is the starting point, the black star the minimum, and each dot is one iterate.
- **On the right, the progress.** The gap $f(x_k) - f^\star$ against the iteration number k, on a log scale. A straight line going down means that the gap is divided by the same factor at every iteration; the steeper, the faster. Around 10⁻¹⁶ the computer runs out of digits: a dotted line marks this floor, and nothing below it is meaningful.

A method keeps its color throughout: gradient descent is vermilion, momentum orange, Nesterov purple, Adam sky blue, Newton blue, damped Newton green, majorization-minimization black, projected gradient yellow with a dark outline, and wine once it uses backtracking. The palette is chosen for color-blind readers.

The first steps are often the most instructive, and they go by quickly: each figure comes with a link to a still image of the whole run.

## Lesson 1. Gradient descent

**The idea.** The gradient $\nabla f(x)$ points in the direction in which f increases the fastest. So take a small step the other way, and start again:

```math
x_{k+1} = x_k - \eta \, \nabla f(x_k)
```

The only choice is the **step size** η.

**The playground.** Take $f(x, y) = x^2 + 10 y^2$, a bowl ten times more curved along y than along x. Its gradient is $(2x, 20y)$. The largest curvature, here 20, will come back in every lesson: we call it **L**.

**One step by hand.** Start from (2.5, 1.5), where the gradient is (5, 30). With η = 0.05, the next point is (2.5 − 0.05 × 5, 1.5 − 0.05 × 30) = (2.25, 0). On this function, the two coordinates never mix, and each step simply multiplies them:

```math
x \leftarrow (1 - 2\eta)\, x \qquad\qquad y \leftarrow (1 - 20\eta)\, y
```

Everything about the step size is in these two factors. The iterates converge when both are between −1 and 1, and the closer to 0, the faster.

| η | factor on x | factor on y | what happens |
|---|---|---|---|
| 0.02 | 0.96 | 0.6 | safe but slow |
| 0.05 = 1/L | 0.9 | 0 | y is solved in one step, x takes its time |
| 0.09 | 0.82 | −0.8 | y changes sign at every step, but both shrink well |
| 0.11 | 0.78 | −1.2 | y grows: divergence |

![Gradient descent with four steps](images/step_size.gif)

> **Takeaway.** Gradient descent converges if and only if η < 2/L = 0.1: below that bound, the larger step converges faster here even though it zigzags, and just above it the iterates diverge.

**What to watch** ([still image](images/step_size.png); darker means a larger step)

1. The palest path curves down to the x-axis, then crawls along it: the steep direction is solved quickly, the flat one is not.
2. The path for η = 0.09 jumps from one side of the valley to the other. It looks clumsy, yet on the right it has the steepest line: the gap is about 10⁻⁶ after 40 iterations.
3. The darkest path zigzags too, but each jump is larger than the last. It leaves the box at the fourth iteration.

**The limit of the method.** The steep direction forbids large steps, and the flat direction needs them. The larger the ratio between the two curvatures, called the **condition number** (10 here), the slower gradient descent is.

<details>
<summary><b>Check yourself.</b> Which step size is the best one here?</summary>

<br>

The slower of the two coordinates sets the pace, so we want the larger of |1 − 2η| and |1 − 20η| to be as small as possible. Increasing η improves the first and, past 1/20, worsens the second. The best compromise is where they are equal: 1 − 2η = 20η − 1, that is η = 1/11 ≈ 0.091, with a factor 9/11 ≈ 0.82. The run with η = 0.09 is almost optimal.

</details>

## Lesson 2. Giving the iterates a memory

**The idea.** Gradient descent forgets everything between two steps. A heavy ball rolling down the same bowl would not: it keeps its speed, accelerates along the flat direction, and averages out the zigzags. Three methods use this idea.

**Momentum** adds to the gradient step a fraction β of the previous move:

```math
x_{k+1} = x_k - \eta \, \nabla f(x_k) + \beta \, (x_k - x_{k-1})
```

**Nesterov** does the same, but first moves with the inertia, and only then looks at the slope, at the point where it has landed:

```math
y_k = x_k + \beta \, (x_k - x_{k-1}) \qquad\qquad x_{k+1} = y_k - \eta \, \nabla f(y_k)
```

**Adam** keeps two running averages, coordinate by coordinate: m, of the gradient, and v, of its square. It moves along the first divided by the square root of the second (both corrected for starting at 0):

```math
x_{k+1} = x_k - \eta \, \frac{\hat m_k}{\sqrt{\hat v_k} + \varepsilon}
```

The division removes the scale of the gradient: η becomes, roughly, the distance traveled along each coordinate at each step.

**Three steps by hand.** Same bowl, same start (2.5, 1.5), η = 0.02 and β = 0.9. The first step is the same for the first three methods, since there is no past yet.

| k | Gradient descent | Momentum | Nesterov |
|---|---|---|---|
| 1 | (2.40, 0.90) | (2.40, 0.90) | (2.40, 0.90) |
| 2 | (2.30, 0.54) | (2.21, 0.00) | (2.22, 0.22) |
| 3 | (2.21, 0.32) | (1.96, −0.81) | (1.97, −0.24) |

At k = 2, momentum is exactly at the bottom of the valley, y = 0, but at full speed: it shoots through to the other side. Nesterov, which looks at the slope ahead, has already started to brake, and overshoots much less.

As for Adam (with η = 0.1), its first step goes to (2.4, 1.4): 0.1 along each coordinate, even though the gradient is six times larger along y.

![First-order methods on f(x, y) = x² + 10y²](images/gd.gif)

> **Takeaway.** With the same step, momentum and Nesterov get close to the minimum much sooner than gradient descent, but f no longer decreases at every iteration.

**What to watch** ([still image](images/gd.png))

1. Momentum (orange) swings around the minimum like a ball in a bowl. On the right, its curve goes up and down for the same reason.
2. Nesterov (purple) swings too, but with smaller loops.
3. Adam (sky blue) leaves along a diagonal, while the other three first dive in the steep direction.
4. The gap first goes below 10⁻² at iteration 79 for gradient descent, 40 for momentum and 25 for Nesterov. For the last two, it may go back above for a while.

<details>
<summary><b>Check yourself.</b> Why does Adam get a larger step than the others?</summary>

<br>

Because its step is a distance, not a multiple of the gradient. With η = 0.02, Adam moves by about 0.02 per iteration along x, and the minimum is 2.5 away: about 125 iterations just to get there, and the figure stops at 100. The step sizes of Adam and of gradient descent are not comparable.

</details>

## Lesson 3. Minimizing a model instead

**The idea.** So far, we only asked in which direction to go. Here is another point of view: around the current iterate, replace f by a simpler function, the **model**, and jump to the minimizer of that model. Then build a new model there, and repeat. Everything depends on the model.

### Newton: the most faithful model

Newton's model is the quadratic function with the same value, the same gradient and the same curvatures as f at $x_k$. With $H(x_k)$ the Hessian, when it is positive definite, the minimizer of the model is

```math
x_{k+1} = x_k - H(x_k)^{-1} \, \nabla f(x_k)
```

**By hand.** On the bowl, H is diagonal, with entries 2 and 20. From (2.5, 1.5), where the gradient is (5, 30), the step is (5/2, 30/20) = (2.5, 1.5), and we land exactly on (0, 0). Each coordinate is divided by its own curvature: the conflict of lesson 1 between steep and flat directions is gone.

### Majorization-minimization: the most careful model

Majorization-minimization, or **MM**, asks for something else: a model $g(\cdot \mid x_k)$ that lies **above** f everywhere, and touches it at $x_k$. Such a model is called a **majorizer**. Minimizing it cannot increase f:

```math
f(x_{k+1}) \;\le\; g(x_{k+1} \mid x_k) \;\le\; g(x_k \mid x_k) \;=\; f(x_k)
```

Read from left to right: g is above f; $x_{k+1}$ minimizes g; g touches f at $x_k$. There is no step size in this argument, and nothing to tune.

How do we find a majorizer? If no curvature of f exceeds L, a round bowl with curvature L in every direction works:

```math
g(x \mid x_k) = f(x_k) + \nabla f(x_k) \cdot (x - x_k) + \frac{L}{2} \, \lVert x - x_k \rVert^2
```

Its minimizer is $x_k - \frac{1}{L} \nabla f(x_k)$. We know this formula: it is gradient descent with η = 1/L. Seen this way, lesson 1 was already about minimizing a model, the round one.

![Newton and MM](images/newton_mm.gif)

> **Takeaway.** Newton reaches the minimum of a quadratic in one step, and MM with the Lipschitz majorizer is exactly gradient descent with step 1/L.

**What to watch** ([still image](images/newton_mm.png))

1. Newton (blue) goes straight to the star in one step: f is quadratic, so the model *is* f.
2. The dashed black circles are the level sets of the majorizer (the Lipschitz majorizer, named after the constant L), and the black cross is its minimizer, the next iterate. The majorizer is round, while the level sets of f are stretched ellipses: it has the right curvature along y, and ten times too much along x.
3. Hence the path of MM: y is solved in one step, then x shrinks by only 0.9 per step.
4. The dashed vermilion line, gradient descent with η = 1/L, runs exactly over the black one. The solid vermilion line is gradient descent with η = 0.02, as in lesson 2.

**The price.** Newton needs the Hessian, and a linear system to solve at each step. That is nothing in dimension 2, and a lot in dimension one million.

<details>
<summary><b>Check yourself.</b> Newton is exact here. Does the starting point matter?</summary>

<br>

No. The step H⁻¹∇f(x) is (2x/2, 20y/20) = (x, y): from any point, it leads to (0, 0). It is also why the condition number plays no role. Both facts come from f being quadratic, and the next lesson takes that away.

</details>

## Lesson 4. A curved valley

**The playground.** Rosenbrock's function is a classic trap:

```math
f(x, y) = (1 - x)^2 + 100 \, (y - x^2)^2
```

The second term digs a narrow valley along the parabola y = x². The first one tilts its floor, very slightly, toward the minimum (1, 1). Falling into the valley is easy; following it is the hard part. At the minimum, the curvature is about 1000 across the valley and 0.4 along it: a condition number of 2500, instead of 10 for our bowl. And now the curvature changes from point to point.

We start from (−1.5, 2), on the wrong side of the bend.

### Every method, on a harder problem

Gradient descent, momentum and Nesterov use η = 0.001, Adam uses η = 0.02, and Newton takes its full step. The run lasts 3000 iterations, so the animation speeds up along the way.

![First-order methods and Newton on Rosenbrock](images/rosenbrock.gif)

> **Takeaway.** In the curved valley of Rosenbrock, gradient descent with a stable step is still far from the minimum after 3000 iterations, momentum, Nesterov and Adam get within 1e-8 of it in 2000 to 2700 iterations, and Newton reaches it in fewer than 10, after one step out of the box.

**What to watch** ([still image](images/rosenbrock.png))

1. Gradient descent (the wide vermilion line) falls into the valley at once, then crawls along the floor. It passes the bend but stops short of the star.
2. Momentum and Nesterov first bounce between the walls. Once in the valley, their speed adds up in the direction of the floor: their gap goes below 10⁻⁸ around iteration 2000, and that of Adam around iteration 2600.
3. Newton's second step leaves the figure through the bottom: f jumps from 6 to about 750. The quadratic model was faithful near the iterate, and the step went far from it. From the next iterate on, Newton is back in the box, and it reaches the minimum at iteration 7.

Newton was lucky to come back. Nothing in the method guarantees it.

### Two ways to be safe

**Damped Newton** keeps Newton's direction $d$, but checks before jumping. It tries the full step t = 1, then halves it until f has really decreased (Armijo's condition):

```math
f(x_k + t\,d) \;\le\; f(x_k) + 10^{-4} \, t \; \nabla f(x_k) \cdot d
```

Trying steps like this is called **backtracking**.

**MM** is safe by construction, as long as its majorizer lies above f. The round bowl must then be as curved as f is at its most curved point. Over the whole box, that is L = 5327, reached in the bottom corners, where no iterate ever goes.

![Lipschitz MM against damped Newton on Rosenbrock](images/rosenbrock_mm.gif)

> **Takeaway.** The Lipschitz majorizer must bound the curvature on the whole box, so with L = 5327 MM takes gradient steps of 1/5327 and after 3000 iterations has only brought f from 12.5 to 4.3, while damped Newton reaches the minimum in about 20 iterations.

**What to watch** ([still image](images/rosenbrock_mm.png))

1. Damped Newton (green) takes the same first step as Newton. The second one, which threw Newton out of the box, is cut to 1/8 of its length.
2. It then follows the bend of the valley in moderate steps, and takes full ones near the minimum, where the model is accurate. It arrives at iteration 22: later than Newton, but f has decreased at every step.
3. MM (black) decreases f at every step too, and barely moves. The black cross, its next iterate, seems to sit on the current one.

Both methods are safe. One checks locally, the other pays everywhere for the worst point of the box. A guarantee is only as good as the majorizer behind it: lesson 6 shows a much better one.

<details>
<summary><b>Check yourself.</b> Gradient descent used η = 0.001 in the first figure. Did lesson 1 allow it?</summary>

<br>

No. With L = 5327, the bound 2/L is about 0.0004. The step 0.001 comes with no guarantee on the box. It works because the curvature along the path is smaller than in the corners; at the starting point, 2 divided by the largest curvature is 0.00096, so even there it is slightly too large. On this run f still decreases at every iteration, but only the experiment says so.

</details>

## Lesson 5. Staying in a set

**The problem.** Back to the bowl $x^2 + 10 y^2$, but now only the points with x + y ≥ 1 are allowed. The minimum (0, 0) is forbidden. The best allowed point is (10/11, 1/11), on the boundary.

**The idea.** Take the gradient step as if there were no constraint. If it leaves the allowed set, go back to the closest allowed point, the **projection** P:

```math
x_{k+1} = P\big(x_k - \eta \, \nabla f(x_k)\big)
```

**One step by hand.** From (−0.5, 2.5), the gradient is (−1, 50). With η = 0.09, the gradient step lands at (−0.41, −2), far outside: the sum of its coordinates is −2.41, and 3.41 is missing to reach 1. The closest allowed point is found by moving perpendicularly to the boundary, so each coordinate gets half of what is missing, 1.705. The next iterate is (1.295, −0.295).

![Projected gradient on x + y ≥ 1](images/projected.gif)

> **Takeaway.** Projected gradient takes the gradient step, then projects it: its first step lands far outside the constraint and is brought back onto the boundary, and it reaches the constrained minimum in a few iterations, while gradient descent zigzags toward the unconstrained one.

**What to watch** ([still image](images/projected.png); the allowed set is in blue)

1. Gradient descent (vermilion) ignores the constraint and goes to the hollow star. Its first iterate is also the intermediate point of projected gradient.
2. The dotted black segments are the projections. The first one is the step we computed; it meets the boundary at a right angle.
3. The second iterate is inside the set: its gradient step needed no projection. From the third on, all the iterates are on the boundary.
4. The method ends on the filled star, and the gradient there is **not** zero.

**How do we know that we have arrived?** Without a constraint, the minimum is where the gradient vanishes. Here, it is where the gradient step and the projection cancel out: the step leaves the set at a right angle, and the projection brings it back to the same point. At (10/11, 1/11), the gradient is (20/11, 20/11), indeed perpendicular to the boundary.

<details>
<summary><b>Check yourself.</b> Why not minimize f without the constraint, and project the result once?</summary>

<br>

Because the closest allowed point is not the best one. The projection of (0, 0) is (1/2, 1/2), where f = 2.75. At the constrained minimum, f = 10/11 ≈ 0.91. The projection measures distances and knows nothing about f, for which moving along y is ten times more expensive than along x. The two have to alternate.

</details>

## Lesson 6. Staying positive

**The problem.** Many unknowns cannot be negative: intensities, concentrations, counts. Here we look for two intensities h = (h₁, h₂), both ≥ 0, that explain 20 observed counts v, when the counts expected from h are Wh, with W a known matrix with positive entries. The mismatch is measured by the Kullback-Leibler divergence, the natural choice for counts that follow a Poisson distribution:

```math
f(h) = \sum_{i=1}^{20} \Big[ v_i \log \frac{v_i}{(Wh)_i} - v_i + (Wh)_i \Big]
```

The data are synthetic, drawn with h = (2, 0). The best fit to these noisy counts is (1.80, 0): the constraint h₂ ≥ 0 is active, as in lesson 5.

**Two ways to solve it.** The first one is lesson 5, with the backtracking of lesson 4: take a gradient step, set the negative coordinates to 0, and halve the step while f does not decrease enough.

The second one is lesson 3, with a majorizer made for this function instead of the round bowl. The logarithm of a sum is what ties h₁ and h₂ together. Since −log is convex, Jensen's inequality bounds it by a sum of separate logarithms, and the resulting majorizer can be minimized exactly, one coordinate at a time:

```math
h_j \leftarrow h_j \times \frac{\sum_i W_{ij} \, v_i / (Wh)_i}{\sum_i W_{ij}}
```

**Read the formula.** The ratio $v_i / (Wh)_i$ compares what was observed with what h predicts. If h predicts too little, the ratios are above 1 and $h_j$ grows; too much, and it shrinks. The factor is a weighted average of these ratios, so it is positive, and a positive h stays positive. No projection, no step size. From the starting point (0.5, 2.5), the first factors are about 1.02 and 0.63: h₁ hardly moves, and h₂ drops to 1.56.

![MM and projected gradient on a KL regression](images/kl.gif)

> **Takeaway.** The multiplicative MM update keeps h > 0 for free, has no step to tune and decreases f at every iteration, but only approaches the active constraint h₂ = 0 geometrically, while projected gradient with backtracking lands on it exactly after 5 iterations and converges about three times faster here, at the price of an initial step to choose.

**What to watch** ([still image](images/kl.png); the allowed set is in blue)

1. The dashed black curves are the level sets of the majorizer. Compare with lesson 3: they are no longer circles. This majorizer adapts to the function, and MM now takes real steps.
2. MM (black) goes smoothly down to the star. Near the axis, each step multiplies h₂ by about 0.82: after 150 iterations it is around 3 × 10⁻¹³, and never 0.
3. Projected gradient (wine) takes a more erratic path, but is exactly on the axis from iteration 5 on. The dotted segments below the axis are its first projections, the same cancellation as at the end of lesson 5.
4. On the right, both end up as straight lines, with different slopes: the gap goes below 10⁻⁶ at iteration 25 for projected gradient, and 77 for MM.

<details>
<summary><b>Check yourself.</b> What happens if MM starts with h₂ = 0?</summary>

<br>

It stays there forever: zero times any factor is zero. This would be fine here, by luck, since the minimizer has h₂ = 0. On other data, MM would be stuck on the wrong edge. Multiplicative updates must start from strictly positive values.

</details>

## Summary

| Method | What it uses | What to choose | Does f decrease at every step? |
|---|---|---|---|
| Gradient descent | gradient | step η | yes, if η < 2/L |
| Momentum, Nesterov | gradient, previous move | η and β | no |
| Adam | running averages of the gradient and of its square | η (a distance) | no |
| Newton | gradient, Hessian | nothing | not guaranteed |
| Damped Newton | gradient, Hessian, values of f | nothing in practice | yes |
| MM | a majorizer of f | the majorizer | yes, always |
| Projected gradient | gradient, projection | step η | yes, if η < 2/L |
| Projected gradient with backtracking | gradient, projection, values of f | an initial step | yes |

Three ideas to keep:

1. **Curvature sets the pace.** The largest one limits the step, and its ratio to the smallest one makes the problem easy or hard.
2. **A step is the minimization of a model.** A round model gives gradient descent, a faithful one gives Newton, a model above f gives MM.
3. **Speed and safety are separate questions.** The fast methods may go up on the way; the safe ones are as fast as their model is good.

These are lessons from small problems in two dimensions, chosen to be seen. The rankings depend on the function, the starting point and the steps: they illustrate mechanisms, and are not a benchmark.

## Note

This repository was built with the assistance of an AI.

## License

- The code is under the [MIT License](LICENSE): reuse it freely, keeping the copyright notice.
- The text of the course and the figures are under [CC BY 4.0](LICENSE-CONTENT): share and adapt them, crediting Vincent Brunet.

To cite this course, see [CITATION.cff](CITATION.cff).
