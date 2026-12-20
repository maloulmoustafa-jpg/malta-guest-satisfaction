"""Builds notebooks 03b, 07d, 07e and 07f.

Usage: python build_extra_notebooks.py [name ...]
"""
import sys, importlib
from pathlib import Path
import nbformat as nbf

NB = Path(__file__).resolve().parent / "notebooks"
BOOKS = {"03b_vader_validation": "nb_03b", "07d_temporal_evaluation": "nb_07d", "07e_sample_and_multiple_tests": "nb_07e",
         "07f_host_groups_and_stability": "nb_07f"}
only = sys.argv[1:]
for name, mod in BOOKS.items():
    if only and name not in only:
        continue
    try:
        cells = importlib.import_module(mod).CELLS
    except ModuleNotFoundError:
        continue
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / f"{name}.ipynb")
    print("built", name)
