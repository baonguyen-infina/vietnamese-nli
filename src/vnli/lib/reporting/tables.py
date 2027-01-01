from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any


class BaseTableExporter(ABC):
    """One row per configuration, one column per dataset."""

    PLUS_MINUS = "±"

    def export(self, rows: Sequence[dict[str, Any]]) -> str:
        if not rows:
            raise ValueError("There are no completed runs to report")
        datasets = sorted({row["dataset"] for row in rows})
        labels = {(row["method"], row["name"]): row["label"] for row in rows}
        cells = {(row["method"], row["name"], row["dataset"]): self._cell(row) for row in rows}
        body = [[self._escape(label), *(cells.get((*key, d), "--") for d in datasets)]
                for key, label in labels.items()]
        return self._render(["Configuration", *datasets], body)

    def _cell(self, row: dict[str, Any]) -> str:
        spread = "" if row["std"] is None else f" {self.PLUS_MINUS} {row['std']:.2f}"
        return f"{row['mean']:.2f}{spread} (n={len(row['seeds'])})"

    def _escape(self, text: str) -> str:
        return text

    @abstractmethod
    def _render(self, header: list[str], body: list[list[str]]) -> str: ...


class MarkdownTableExporter(BaseTableExporter):
    def _render(self, header, body) -> str:
        lines = [header, ["---"] * len(header), *body]
        return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


class LatexTableExporter(BaseTableExporter):
    PLUS_MINUS = r"$\pm$"

    def _escape(self, text: str) -> str:
        for character in "&%_#":
            text = text.replace(character, "\\" + character)
        return text

    def _render(self, header, body) -> str:
        rows = [" & ".join(line) + r" \\" for line in body]
        return "\n".join([r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\toprule",
                          " & ".join(header) + r" \\", r"\midrule", *rows, r"\bottomrule",
                          r"\end{tabular}", ""])
