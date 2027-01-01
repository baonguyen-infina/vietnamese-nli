"""Structural rules of the code base."""
import ast
import json
import re
from pathlib import Path

import pytest

from vnli.cli.app import Application

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "vnli"


class TestDependencies:
    FORBIDDEN = {"lib": ("vnli.grip", "vnli.sahlm", "vnli.cli"),
                 "grip": ("vnli.sahlm", "vnli.cli"), "sahlm": ("vnli.grip", "vnli.cli")}

    @pytest.mark.parametrize("layer", FORBIDDEN)
    def test_layers_only_depend_downwards(self, layer):
        for path in (PACKAGE / layer).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) else (
                    [item.name for item in node.names] if isinstance(node, ast.Import) else [])
                for name in names:
                    assert not name.startswith(self.FORBIDDEN[layer]), f"{path} imports {name}"


class TestObjectOrientation:
    def test_the_console_entry_point_is_the_only_module_level_function(self):
        functions = [f"{path.relative_to(PACKAGE)}:{node.name}"
                     for path in PACKAGE.rglob("*.py")
                     for node in ast.parse(path.read_text(encoding="utf-8")).body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        assert functions == ["cli/app.py:main"]


class TestNotebooks:
    NOTEBOOKS = sorted((ROOT / "notebooks").rglob("*.ipynb"))

    def test_both_methods_have_notebooks(self):
        assert {path.parent.name for path in self.NOTEBOOKS} == {"grip", "sahlm"}
        assert len(self.NOTEBOOKS) == 9

    @pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: f"{path.parent.name}/{path.stem}")
    def test_every_cli_call_parses_and_no_model_code_is_present(self, path, paths):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        parser, calls = Application(paths).parser, 0
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert not cell["outputs"]
            source = "".join(cell["source"])
            assert not re.search(r"^\s*(def|class|import torch)\b", source, re.M)
            variables = dict(re.findall(r'^(\w+) = "([^"]*)"', source, re.M))
            for line in source.replace("\\\n", " ").splitlines():
                if not line.startswith("!vnli "):
                    continue
                arguments = re.sub(r"\{(\w+)\}", lambda m, known=variables: known.get(m[1], "42"),
                                   line.removeprefix("!vnli ")).split()
                parsed = parser.parse_args(arguments)
                calls += 1
                configs = getattr(parsed, "config", None) or []
                for config in [configs] if isinstance(configs, str) else configs:
                    assert (ROOT / config).exists(), config
        assert calls
