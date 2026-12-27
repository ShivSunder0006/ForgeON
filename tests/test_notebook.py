import ast

import nbformat

from forgeon.config import repo_root


def test_smoke_notebook_is_valid_and_has_no_saved_output():
    notebook = nbformat.read(repo_root() / "notebooks/kaggle/00_smoke.ipynb", as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert not cell.outputs
