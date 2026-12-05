"""Convert the percent-format source (src_notebook.py) into a Jupyter/Colab notebook.

Cells start with '# %%' (code) or '# %% [markdown]' (markdown; each line prefixed with '# ').
Usage: python tools/build_notebook.py notebook_src.py bond_risk_premia_ml_replication.ipynb
"""
import json
import sys


def parse(src):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        if lines:
            cells.append((kind, lines))

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def to_ipynb(cells):
    nb_cells = []
    for kind, lines in cells:
        text = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": text}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    return {"cells": nb_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"provenance": []}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    nb = to_ipynb(parse(open(src, encoding="utf-8").read()))
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Wrote {dst}: {len(nb['cells'])} cells")
