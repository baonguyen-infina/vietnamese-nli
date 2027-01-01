from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any


class SeedAggregator:
    """Mean and sample standard deviation (n - 1) of test Macro-F1, in percent."""

    @staticmethod
    def aggregate(results: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for item in results:
            groups[item["method"], item["name"], item["dataset"]].append(item)
        rows = []
        for (method, name, dataset), members in sorted(groups.items()):
            scores = [100 * item["test"]["macro_f1"] for item in members]
            rows.append({"method": method, "name": name, "label": members[0]["label"],
                         "dataset": dataset, "seeds": sorted(m["seed"] for m in members),
                         "mean": statistics.mean(scores),
                         "std": statistics.stdev(scores) if len(scores) > 1 else None})
        return rows
