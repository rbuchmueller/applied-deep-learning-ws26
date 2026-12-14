
import ast
from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

repo = Path(__file__).resolve().parents[1]
project = repo / "artist_classification"

if not (project / "pyfiles4training").is_dir():
    project = repo
def get_function(file_name, function_name):
    path = project / "pyfiles4training" / file_name
    code = ast.parse(path.read_text(encoding="utf-8"))
    function = next(x for x in code.body if isinstance(x, ast.FunctionDef) and x.name == function_name)
    values = {"torch": torch, "F": F, "np": np, "Image": Image}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), values)
    return values[function_name]


def test_files():
    # Check if the four scripts and five notebooks are valid files
    scripts = sorted((project / "pyfiles4training").glob("*.py"))
    notebooks = sorted((project / "analysis").glob("*.ipynb"))
    assert len(scripts) >= 4
    assert len(notebooks) >= 5
    for file in scripts:
        compile(file.read_text(encoding="utf-8"), str(file), "exec")
    for file in notebooks:
        nbformat.validate(nbformat.read(file, as_version=4))


def test_color_palettes():
    make_palette = get_function("04_dinov3contrastive_with_color.py", "palette_descriptor")
    red = make_palette(Image.new("RGB", (64, 64), "red"))
    blue = make_palette(Image.new("RGB", (64, 64), "blue"))
    assert np.isclose(np.linalg.norm(red), 1.0)
    assert np.isclose(np.linalg.norm(blue), 1.0)
    assert float(red @ blue) < float(red @ red)


def test_contrastive_loss():
    loss = get_function("03_dinov3contrastive.py", "contrastive_loss")
    images = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    same_groups = torch.tensor([0, 0, 1, 1])
    wrong_groups = torch.tensor([0, 1, 0, 1])
    assert loss(images, same_groups, 0.1) < loss(images, wrong_groups, 0.1)
    with pytest.raises(ValueError):
        loss(images, torch.tensor([0, 1, 2, 3]), 0.1)
