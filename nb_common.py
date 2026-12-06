"""Shared helpers for the notebooks added after the proposal feedback (03b, 07d, 07e)."""
import nbformat as nbf

SETUP = """import sys, warnings
from pathlib import Path
PROJECT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "config.py").exists()), None)
if PROJECT is None:
    raise FileNotFoundError(f"The project folder was not found from {Path.cwd()}. Open this notebook from the notebooks "
                            "folder inside 3_Project_code/project, the folder that also holds src, data and results.")
sys.path.insert(0, str(PROJECT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import config, data_prep, sentiment, features, evaluation, explain, style
style.apply()
print("FAST_MODE =", config.FAST_MODE)"""


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


try:
    from nb_feedback_findings import FINDINGS
except ImportError:
    FINDINGS = {}


class _Found(dict):
    def __missing__(self, key):
        return md(FINDINGS.get(key, "**What was found.** (to be written after the run)"))


FOUND = _Found()
