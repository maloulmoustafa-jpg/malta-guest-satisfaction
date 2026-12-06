"""Rebuilds the text of notebooks without rerunning them.

The notebook is rebuilt from the builder, then each code cell takes the outputs of the executed
cell with identical code, so only markdown changes. Use after editing commentary only.

    python refresh_text.py 00_project_setup 03_sentiment_vader 09_research_conclusions
"""
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parent / "notebooks"
names = sys.argv[1:]
old = {n: nbf.read(NB / f"{n}.ipynb", as_version=4) for n in names}
subprocess.run([sys.executable, "build_notebooks.py", *names], check=True, cwd=Path(__file__).resolve().parent)
for n in names:
    done = {c["source"]: c for c in old[n].cells if c["cell_type"] == "code"}
    nb = nbf.read(NB / f"{n}.ipynb", as_version=4)
    missing = 0
    for c in nb.cells:
        if c["cell_type"] == "code":
            if c["source"] in done:
                c["outputs"], c["execution_count"] = done[c["source"]]["outputs"], done[c["source"]]["execution_count"]
            else:
                missing += 1
    nb.metadata = old[n].metadata
    assert missing == 0, f"{n}: {missing} code cells changed, rerun this notebook instead"
    nbf.write(nb, NB / f"{n}.ipynb")
    print(n, "text refreshed, outputs kept")
