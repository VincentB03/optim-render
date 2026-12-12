"""Two-panel figures and GIFs: the plotting library. The figures themselves are
in figures.py."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import AbstractMovieWriter, FuncAnimation
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, to_rgb
from matplotlib.patheffects import Normal, Stroke
from PIL import Image

from .problems import Coordinates, Problem

# One fixed color per method, the same in every figure: the eight colors of Okabe
# and Ito, made for color-blind readers, and for the ninth method the wine of Paul
# Tol, made for them too. Two methods of one figure never oppose a red and a green.
COLORS = {
    "GD": "#D55E00",  # vermilion
    "Momentum": "#E69F00",  # orange
    "Nesterov": "#CC79A7",  # reddish purple
    "Adam": "#56B4E9",  # sky blue
    "Newton": "#0072B2",  # blue
    "Damped Newton": "#009E73",  # bluish green
    "MM": "#000000",  # black
    "Projected gradient": "#F0E442",  # yellow
    "Projected gradient with backtracking": "#882255",  # wine
}

# Yellow is too pale for a white background: its lines get a dark outline.
OUTLINED = {"Projected gradient"}

# Resolution of the GIFs: 1200 × 500 pixels for the 12 × 5 inch figure.
GIF_DPI = 100

# Smallest gap drawn on the log axis of the right panel.
GAP_FLOOR = 1e-16

# Projection segments are drawn for the first iterations only. The next ones start
# and end almost at the same points, and would pile up into a block at the minimum.
PROJECTION_SEGMENTS = 8


@dataclass
class Run:
    """A trajectory, and how to draw it."""

    xs: np.ndarray
    # Measure f(x_k) - f* against the constrained minimum instead of the unconstrained one.
    constrained: bool = False
    # Dashed line, drawn above the solid ones so that a solid line it coincides
    # with still shows between the dashes.
    dashed: bool = False
    # majorant(x, x_k) = g(x | x_k), for an MM run: animate() draws its level
    # sets around the current iterate x_k, and its minimizer x_{k+1}.
    majorant: Callable[[Coordinates, np.ndarray], float | np.ndarray] | None = None
    # For a projected-gradient run with this step: draw, at each of the first
    # PROJECTION_SEGMENTS iterations, the dotted segment from
    # x_k - step * grad f(x_k) to its projection x_{k+1}.
    # A number, or an array with the step of each iteration (backtracking).
    projection_step: float | np.ndarray | None = None
    # Wider line drawn below the others, so that both show where another line
    # runs over it. Opaque: a paler vermilion would look like the orange.
    under: bool = False
    # For several runs of one method (GD with different steps): a number in
    # [0, 1] that picks the run's color in a sequential palette of the method's
    # color, from light (0) to dark (1). None: the method's color.
    shade: float | None = None


# Levels of g(. | x_k) drawn by animate(): g_min + MAJORANT_LEVELS * (f(x_k) - g_min).
# The level 1 is the one through x_k, where g touches f.
MAJORANT_LEVELS = np.array([0.1, 0.3, 0.6, 1.0, 1.6])


def _method(label):
    # The method name is the part before " (": "GD (unconstrained)" is "GD".
    return label.split(" (")[0]


def color_of(label: str, shade: float | None = None) -> tuple[float, float, float]:
    color = np.array(to_rgb(COLORS[_method(label)]))
    if shade is None:
        return tuple(color)
    # Sequential palette of one hue: the method's color mixed with white for
    # shade < 0.5, with black for shade > 0.5. The ends stop short of white
    # and black so that every run stays visible on the level sets.
    white, black = np.ones(3), np.zeros(3)
    light, dark = 0.6 * white + 0.4 * color, 0.55 * color + 0.45 * black
    if shade <= 0.5:
        return tuple(light + (color - light) * shade / 0.5)
    return tuple(color + (dark - color) * (shade - 0.5) / 0.5)


def draw_feasible_set(ax: Axes, problem: Problem, X: np.ndarray, Y: np.ndarray) -> None:
    # Shade the feasible set {value >= 0} in pale blue, with a sharp boundary.
    V = problem.project.value((X, Y))
    ax.contourf(X, Y, V, levels=[0, np.inf], colors=["#d6e6f7"], zorder=1)
    ax.contour(X, Y, V, levels=[0], colors=["#2f6db5"], linewidths=1.2, zorder=3)


def _draw_majorant(ax, run, k, X, Y, color):
    # Level sets of g(. | x_k) and its minimizer x_{k+1} (the next MM iterate).
    # Returns the artists drawn, or none past the last iterate or once g is flat.
    if k + 1 >= len(run.xs):
        return []
    x_k, x_next = run.xs[k], run.xs[k + 1]
    g_min = run.majorant(x_next, x_k)
    spread = run.majorant(x_k, x_k) - g_min  # g(x_k | x_k) = f(x_k)
    if not spread > 0:
        return []
    G = run.majorant((X, Y), x_k)
    levels = g_min + MAJORANT_LEVELS * spread
    cs = ax.contour(
        X, Y, G, levels=levels, colors=[color], linewidths=0.8, linestyles="--", zorder=3
    )
    (argmin,) = ax.plot(*x_next, "x", color=color, markersize=8, mew=1.8, zorder=6)
    return [cs, argmin]


def _projection_segments(ax, problem, run):
    # One line for all the segments z_j -> x_{j+1}, with z_j = x_j - step * grad f(x_j),
    # separated by NaN rows so that matplotlib does not join them. Returns the
    # line, empty, and the points that draw(k) reveals.
    steps = np.broadcast_to(run.projection_step, (len(run.xs) - 1,))[:PROJECTION_SEGMENTS]
    xs = run.xs[: len(steps) + 1]
    z = np.array([x - step * problem.grad(x) for x, step in zip(xs[:-1], steps, strict=True)])
    gaps = np.full_like(z, np.nan)
    points = np.stack([z, xs[1:], gaps], axis=1).reshape(-1, 2)
    (line,) = ax.plot([], [], ":", color="black", lw=1.2, zorder=6.5)
    return line, points


def _in_box(problem, xs):
    # For each iterate, whether it lies in the plotting box.
    (x0, x1), (y0, y1) = problem.xlim, problem.ylim
    return (x0 <= xs[:, 0]) & (xs[:, 0] <= x1) & (y0 <= xs[:, 1]) & (xs[:, 1] <= y1)


def _show_projection_starts(ax, problem, segments):
    # A projection segment starts at the gradient step x_k - t grad f(x_k),
    # outside the feasible set. On the orthant (KL), the box is inside the set
    # (f is only defined there), so these starts are below or left of the box.
    # The view is widened to show them, with a margin; the level sets and the
    # feasible set are drawn on the box only, and the rest stays white.
    if not segments:
        return
    starts = np.concatenate([points[0::3] for _, points in segments])
    (x0, x1), (y0, y1) = problem.xlim, problem.ylim
    lo = np.minimum(starts.min(axis=0), (x0, y0))
    hi = np.maximum(starts.max(axis=0), (x1, y1))
    if np.all(lo == (x0, y0)) and np.all(hi == (x1, y1)):
        return  # every start is in the box
    margin = 0.05 * np.array([x1 - x0, y1 - y0])
    lo = np.where(lo < (x0, y0), lo - margin, lo)
    hi = np.where(hi > (x1, y1), hi + margin, hi)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])


def _draw_landscape(ax, problem, xlim, ylim, show_constraint, n_levels):
    # Level sets of f on the box xlim × ylim (log scale), the feasible set and
    # the minimizers. Returns the grid, for the majorizer.
    X, Y = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    # Levels measured from the minimum: the unconstrained one if there is one.
    f_min = problem.f_star if problem.f_star is not None else problem.f_star_constrained
    Z = problem.f((X, Y)) - f_min
    levels = np.geomspace(max(Z.min(), Z.max() * 1e-4), Z.max(), n_levels)
    ax.contourf(
        X, Y, Z, levels=levels, norm=LogNorm(), cmap="Greys", alpha=0.08, extend="both", zorder=0
    )
    if show_constraint:
        draw_feasible_set(ax, problem, X, Y)
    ax.contour(X, Y, Z, levels=levels, colors="0.6", linewidths=0.5, zorder=2)
    if show_constraint:
        # Hollow star: unconstrained minimum, if any. Filled star: constrained minimum.
        if problem.x_star is not None:
            ax.plot(*problem.x_star, "*", mfc="white", mec="black", markersize=14, zorder=6)
        ax.plot(*problem.x_star_constrained, "*", color="black", markersize=14, zorder=6)
    else:
        ax.plot(*problem.x_star, "*", color="black", markersize=14, zorder=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    return X, Y


def _style(label, run):
    # Line style of a run, shared by both panels.
    if _method(label) in OUTLINED:
        outline = [Stroke(linewidth=3.0, foreground="0.25"), Normal()]
        return dict(ls="-", lw=1.8, zorder=4, path_effects=outline)
    if run.dashed:
        # Long gaps and no markers, so that what lies below shows through.
        return dict(ls=(0, (5, 4)), lw=1.5, zorder=5)
    if run.under:
        return dict(ls="-", lw=3.0, zorder=3.5)
    return dict(ls="-", lw=1.5, zorder=4)


def _draw_paths(ax, problem, runs):
    # Empty trajectory lines (and projection segments) on ax, for draw(k) to fill.
    paths, segments = [], []
    for label, run in runs.items():
        color = color_of(label, run.shade)
        (path,) = ax.plot(
            [],
            [],
            marker=None if run.dashed else "o",
            markersize=4 if run.under else 2.5,
            color=color,
            label=label,
            **_style(label, run),
        )
        # A segment is drawn if one of its ends is in the box: a run that
        # leaves the box exits through the frame (and comes back, like Newton
        # on Rosenbrock). Between two iterates outside, a diverging run would
        # cross the box back and forth over the other runs: an iterate whose
        # neighbors are outside too is replaced by NaN, which breaks the line.
        outside = ~_in_box(problem, run.xs)
        hidden = outside & np.r_[True, outside[:-1]] & np.r_[outside[1:], True]
        xs = np.where(hidden[:, None], np.nan, run.xs)
        paths.append((path, xs))
        if run.projection_step is not None:
            segments.append(_projection_segments(ax, problem, run))
        ax.plot(*run.xs[0], "o", mfc="white", mec="black", markersize=7, zorder=7)
    return paths, segments


def _draw_floor(fig, ax, gaps):
    # Grey dotted line at GAP_FLOOR, labelled "machine precision" above it, on
    # the right. The line is drawn below the curves. The label goes to the
    # rightmost place, closest to the line, where it crosses no curve: some
    # curves run just above the floor (rounding noise in f), or come down to
    # it near the right edge.
    ax.axhline(GAP_FLOOR, color="0.5", ls=":", lw=1.2, zorder=1)
    label = ax.annotate(
        "machine precision",
        xy=(1, GAP_FLOOR),
        xycoords=ax.get_yaxis_transform(),  # x in axes fraction, y in data
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color="0.35",
        fontsize="small",
        zorder=1,
    )
    fig.draw_without_rendering()  # lays the figure out, for the positions below
    renderer = fig.canvas.get_renderer()
    # Points of every curve in pixels, 20 per segment so that a steep segment
    # between two points far apart is caught too.
    t = np.linspace(0, 1, 20)[:, None]
    points = []
    for gap in gaps:
        p = ax.transData.transform(np.column_stack([np.arange(len(gap)), gap]))
        points.append((p[:-1, None, :] * (1 - t) + p[1:, None, :] * t).reshape(-1, 2))
    points = np.concatenate(points)
    pad = 5  # pixels around the label: the width of the lines, and some air

    def free():
        box = label.get_window_extent(renderer)
        inside = (
            (box.x0 - pad <= points[:, 0])
            & (points[:, 0] <= box.x1 + pad)
            & (box.y0 - pad <= points[:, 1])
            & (points[:, 1] <= box.y1 + pad)
        )
        return not inside.any()

    # Candidates by increasing distance from the right end, on the line: the
    # label moves left by up to half the axis, then up by up to one decade.
    for lift in np.linspace(0, 1, 5):
        for x in np.linspace(1, 0.5, 26):
            label.xy = (x, GAP_FLOOR * 10**lift)
            if free():
                return
    label.xy = (1, GAP_FLOOR)  # no free place: back to the default one


def _figure(problem, trajectories, title, show_constraint, with_majorant=False):
    # Builds the two-panel figure with empty curves, and returns draw(k),
    # which shows iterations 0..k. plot() calls it once, animate() once per frame.
    # with_majorant: also draw the majorizer of the runs that have one (animate only).
    runs = {label: r if isinstance(r, Run) else Run(r) for label, r in trajectories.items()}
    fig, (ax_path, ax_gap) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    fig.suptitle(title)

    # Left panel: level sets of f and the trajectories.
    X, Y = _draw_landscape(ax_path, problem, problem.xlim, problem.ylim, show_constraint, 17)
    ax_path.set_xlabel(problem.axis_labels[0])
    ax_path.set_ylabel(problem.axis_labels[1])
    paths, segments = _draw_paths(ax_path, problem, runs)
    _show_projection_starts(ax_path, problem, segments)

    # Right panel: f(x_k) - f* against k, on a log scale.
    ax_gap.set_yscale("log")
    ax_gap.grid(alpha=0.3)
    ax_gap.set_xlabel("k")
    ax_gap.set_ylabel(r"$f(x_k) - f^\star$")
    curves = []
    for label, run in runs.items():
        f_star = problem.f_star_constrained if run.constrained else problem.f_star
        # Floor at machine precision: an exact 0 (Newton) or a tiny negative gap
        # from rounding could not be drawn on a log axis.
        gap = np.maximum(problem.f(run.xs.T) - f_star, GAP_FLOOR)
        (curve,) = ax_gap.plot([], [], color=color_of(label, run.shade), **_style(label, run))
        curves.append((curve, gap, _in_box(problem, run.xs)))

    # The curves start empty, so the axis limits are set from the full data.
    n_frames = max(len(run.xs) for run in runs.values())
    all_gaps = np.concatenate([gap for _, gap, _ in curves])
    # The top of the axis is set by the iterates inside the left panel's box
    # only: a run that leaves the box (and diverges) leaves the right panel
    # through its top too, and its curve is cut there.
    gaps_in_box = np.concatenate([gap[inside] for _, gap, inside in curves])
    # A one-iteration margin on each side keeps a drop at k = 0 (Newton) off the axis.
    ax_gap.set_xlim(-1, n_frames)
    ax_gap.set_ylim(all_gaps.min() / 3, gaps_in_box.max() * 3)

    for ax in (ax_path, ax_gap):
        ax.spines[["top", "right"]].set_visible(False)
    handles = [path for path, _ in paths]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(runs), frameon=False)
    if any(gap.min() <= GAP_FLOOR for _, gap, _ in curves):
        _draw_floor(fig, ax_gap, [gap for _, gap, _ in curves])

    majorant_artists = []  # drawn at the previous frame, removed at the next one

    def draw(k):
        for path, xs in paths:
            path.set_data(xs[: k + 1, 0], xs[: k + 1, 1])
        for curve, gap, _ in curves:
            curve.set_data(np.arange(min(k + 1, len(gap))), gap[: k + 1])
        for line, points in segments:
            # Iterations 0..k-1 produced x_1..x_k: 3 rows per segment (start, end, gap).
            line.set_data(points[: 3 * k, 0], points[: 3 * k, 1])
        while majorant_artists:
            majorant_artists.pop().remove()
        if with_majorant:
            for label, run in runs.items():
                if run.majorant is not None:
                    majorant_artists.extend(
                        _draw_majorant(ax_path, run, k, X, Y, color_of(label, run.shade))
                    )
        return (
            [path for path, _ in paths]
            + [curve for curve, _, _ in curves]
            + [line for line, _ in segments]
            + majorant_artists
        )

    return fig, draw, n_frames


def plot(
    problem: Problem,
    trajectories: Mapping[str, np.ndarray | Run],
    filename: Path,
    title: str,
    show_constraint: bool = False,
) -> None:
    fig, draw, n_frames = _figure(problem, trajectories, title, show_constraint)
    draw(n_frames - 1)
    fig.savefig(filename, dpi=150)
    plt.close(fig)


class GifWriter(AbstractMovieWriter):
    """Writes a GIF whose frames all share one palette.

    matplotlib's PillowWriter lets Pillow choose a palette per frame; Pillow
    then cannot store a frame as its difference with the previous one, and the
    GIF is several times larger. Here the palette is pure white plus 255
    colors chosen on the first frame, which shows the whole background, and
    the last one, which shows every curve. Each pixel takes
    the nearest palette color, computed here: Pillow's own mapping is
    approximate and turns the white background light grey."""

    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi=dpi)
        self.frames = []

    def grab_frame(self, **savefig_kwargs):
        buf = BytesIO()
        self.fig.savefig(buf, **{**savefig_kwargs, "format": "rgba", "dpi": self.dpi})
        frame = Image.frombuffer("RGBA", self.frame_size, buf.getbuffer(), "raw", "RGBA", 0, 1)
        self.frames.append(np.asarray(frame.convert("RGB")))

    def finish(self):
        first_and_last = Image.fromarray(np.concatenate([self.frames[0], self.frames[-1]]))
        chosen = first_and_last.quantize(colors=255, dither=Image.Dither.NONE)
        palette = np.array([255, 255, 255] + chosen.getpalette()[: 3 * 255]).reshape(-1, 3)
        frames = [self._to_palette(frame, palette) for frame in self.frames]
        frames[0].save(
            self.outfile,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / self.fps),
            loop=0,
        )

    @staticmethod
    def _to_palette(frame, palette):
        # Nearest palette color for each distinct color of the frame, then
        # for each pixel. Colors are packed into one integer for np.unique.
        packed = frame.astype(np.int32) @ np.array([1 << 16, 1 << 8, 1])
        colors, inverse = np.unique(packed.ravel(), return_inverse=True)
        rgb = np.stack([colors >> 16, (colors >> 8) & 255, colors & 255], axis=1)
        nearest = ((rgb[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        image = Image.fromarray(nearest[inverse].reshape(frame.shape[:2]).astype(np.uint8), "P")
        image.putpalette(palette.ravel().tolist())
        return image


def log_spaced(n: int, count: int) -> np.ndarray:
    """Iterations to show among 0..n-1 with about count frames: 0, then
    iterations evenly spaced on a log scale up to n - 1. The first ones are
    consecutive (rounding merges them), the last ones far apart."""
    ks = np.geomspace(1, n - 1, count - 1).round().astype(int)
    return np.unique(np.concatenate([[0], ks]))


def animate(
    problem: Problem,
    trajectories: Mapping[str, np.ndarray | Run],
    filename: Path,
    title: str,
    show_constraint: bool = False,
    fps: int = 20,
    log_frames: int | None = None,
) -> None:
    # log_frames: if given, the GIF shows only about that many iterations,
    # spaced on a log scale (log_spaced), to keep long runs light. Each frame
    # still draws every iteration up to its own: the trajectories are unchanged.
    fig, draw, n_frames = _figure(problem, trajectories, title, show_constraint, with_majorant=True)
    frames = range(n_frames) if log_frames is None else log_spaced(n_frames, log_frames)
    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps, blit=True)
    # dpi given explicitly: by default the GIF takes fig.dpi, which some
    # backends double on high-resolution screens (macOS), and so does its size.
    anim.save(filename, writer=GifWriter(fps=fps), dpi=GIF_DPI)
    plt.close(fig)


def render(
    problem: Problem,
    path: Path,
    trajectories: Mapping[str, np.ndarray | Run],
    log_frames: int | None = None,
    **kwargs: Any,
) -> None:
    # path: a Path without extension, whose folder exists.
    plot(problem, trajectories, path.with_suffix(".png"), **kwargs)
    animate(problem, trajectories, path.with_suffix(".gif"), log_frames=log_frames, **kwargs)
