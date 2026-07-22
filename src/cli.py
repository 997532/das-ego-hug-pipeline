"""Console entry points for the installed :mod:`hug` package.

Imports stay inside each function so ``hug --help`` style entry points do not
eagerly initialize PyTorch, CUDA, MANO, or the visualization stack.
"""


def _run(command) -> None:
    import tyro

    tyro.cli(command)


def app() -> None:
    from .app import app as command

    _run(command)


def infer() -> None:
    from .inference import main as command

    _run(command)


def prepare() -> None:
    from .prepare_inputs import main as command

    _run(command)


def train() -> None:
    from .train import main as command

    _run(command)


def visualize() -> None:
    from .visualize_predictions import visualize as command

    _run(command)
