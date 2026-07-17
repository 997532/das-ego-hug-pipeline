"""Console-script wrappers for the installed ``hug`` package."""

from __future__ import annotations


def train() -> None:
    import tyro

    from .train import main

    tyro.cli(main)


def infer() -> None:
    import tyro

    from .inference import main

    tyro.cli(main)


def prepare_inputs() -> None:
    import tyro

    from .prepare_inputs import main

    tyro.cli(main)


def visualize() -> None:
    import tyro

    from .visualize_predictions import visualize as command

    tyro.cli(command)


def app() -> None:
    import tyro

    from .app import app as command

    tyro.cli(command)


def compute_norm_stats() -> None:
    import tyro

    from .utils.compute_norm_stats import main

    tyro.cli(main)
