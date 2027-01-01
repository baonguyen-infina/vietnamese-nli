from __future__ import annotations

from pathlib import Path


class FigureExporter:
    """Publication figures built from saved reports."""

    @staticmethod
    def confusion(matrix: list[list[int]], labels: list[str], path: Path) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot

        figure, axis = pyplot.subplots(figsize=(4.2, 3.8))
        shares = [[value / max(sum(row), 1) for value in row] for row in matrix]
        axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                axis.text(j, i, f"{value}\n{shares[i][j]:.1%}", ha="center", va="center",
                          color="white" if shares[i][j] > 0.5 else "black")
        axis.set_xticks(range(len(labels)), labels, rotation=20)
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Gold")
        figure.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
        pyplot.close(figure)
        return path
