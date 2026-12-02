"""Where the analysis scripts write their figures.

The output folder is, in order of preference:

1. the folder named by the environment variable ``PEC_APERTURE_RESULTS``;
2. ``results/`` in the repository checkout, when the package is used from one
   (editable install, ``pip install -e .``);
3. ``results/`` in the current working directory (regular install).

The folder is created on first import.  Using ``__file__`` of this module rather
than of the calling script keeps this working when the scripts are run cell by
cell (VS Code / Spyder interactive windows define no ``__file__``).
"""
import os
from pathlib import Path


def _results_dir():
    """Return the output folder for figures as a Path (see module docstring)."""
    override = os.environ.get("PEC_APERTURE_RESULTS")
    if override:
        return Path(override).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]      # src/pec_circular_aperture/ -> repo
    if (repo_root / "pyproject.toml").is_file():
        return repo_root / "results"
    return Path.cwd() / "results"


RESULTS = _results_dir()
RESULTS.mkdir(parents=True, exist_ok=True)
