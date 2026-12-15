"""Root-tip detection on synthetic plates and a PID-controlled pipetting gantry."""

from pathlib import Path

PROJECT_NAME = "root-tip-detection-robot"


def find_project_root(start: Path) -> Path:
    """The nearest folder above `start` whose pyproject.toml is this project's; else the working directory.

    From a `uv sync` checkout that is the project folder, whether the package is installed from
    src/ (editable) or copied into the project's .venv. Installed anywhere else, default paths
    (models/, outputs/, data/) are taken from the folder the command runs in.
    """
    for folder in Path(start).resolve().parents:
        pyproject = folder / "pyproject.toml"
        if pyproject.is_file() and f'name = "{PROJECT_NAME}"' in pyproject.read_text(encoding="utf-8"):
            return folder
    return Path.cwd()


# The project folder (with pyproject.toml): default paths are built from it, so the commands work
# from any working directory.
PROJECT_ROOT = find_project_root(Path(__file__))
