"""Command line: python -m optim_render [figure ...] builds the figures of the course."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from .figures import FIGURES, lesson

# images/ of the repository, wherever the command is run from. If the package is
# installed outside a checkout (not with pip install -e): images/ of the current folder.
ROOT = Path(__file__).resolve().parents[2]
IMAGES = (ROOT if (ROOT / "pyproject.toml").is_file() else Path.cwd()) / "images"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m optim_render",
        description="Build the figures of the course, each as a PNG and a GIF.",
    )
    parser.add_argument(
        "figures", nargs="*", metavar="figure", help="figures to build (default: all of them)"
    )
    parser.add_argument("--list", action="store_true", help="list the figures and exit")
    parser.add_argument(
        "-o", "--output", type=Path, default=IMAGES, help="output folder (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    if args.list:
        for name, figure in FIGURES.items():
            print(f"{name}: {lesson(figure)}")
        return
    unknown = [name for name in args.figures if name not in FIGURES]
    if unknown:
        parser.error(f"unknown figure: {', '.join(unknown)} (figures: {', '.join(FIGURES)})")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.figures or FIGURES:
        print(f"{name}: {lesson(FIGURES[name])}")
        FIGURES[name](args.output)


if __name__ == "__main__":
    main()
