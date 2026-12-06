"""Places the commentary from commentary.py into the executed notebooks without rerunning them.

Each notebook gets an opening summary (objective and plan), a note above every code cell
(what it does, the decision and why, business impact), result notes after key charts and
tests, and a closing overview. Safe to run again, since old commentary cells are replaced.

    python add_commentary.py                 # all notebooks
    python add_commentary.py 06_shap_and_stability
"""
import sys
from pathlib import Path

import nbformat as nbf

from commentary import C, INTRO, OUTRO, RESULTS

NB = Path(__file__).resolve().parent / "notebooks"


def _md(text):
    m = nbf.v4.new_markdown_cell(text)
    m["metadata"]["commentary"] = True
    return m


def with_commentary(cells, name):
    cells = [c for c in cells if not c.get("metadata", {}).get("commentary")]
    if name not in C:  # notebooks 00 to 04 carry their markdown inline (nb_part1.py)
        return cells
    if cells and cells[0]["cell_type"] == "markdown" and name in INTRO:
        cells[0]["source"] = INTRO[name]
        # the builder's short section headings are replaced by the numbered step headers
        cells = [cells[0]] + [c for c in cells[1:] if c["cell_type"] == "code"]
    notes, results = C[name], RESULTS.get(name, {})
    n_code = sum(c["cell_type"] == "code" for c in cells)
    assert n_code == len(notes), f"{name}: {n_code} code cells but {len(notes)} notes"
    out, i = [], 0
    for c in cells:
        if c["cell_type"] == "code":
            out += [_md(notes[i]), c]
            if i in results:
                out.append(_md(results[i]))
            i += 1
        else:
            out.append(c)
    if name in OUTRO:
        out.append(_md(OUTRO[name]))
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or list(C):
        path = NB / f"{name}.ipynb"
        nb = nbf.read(path, as_version=4)
        nb.cells = with_commentary(nb.cells, name)
        nbf.write(nb, path)
        print("commentary added to", name)
