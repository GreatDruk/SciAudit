"""Compute verdict, evidence, ranking, and human correction metrics."""

from dataclasses import dataclass
from typing import TypedDict


class Ratio(TypedDict):
    numerator: int | float
    denominator: int
    value: float | None


def _ratio(
    numerator: int | float, denominator: int, *, empty: float | None = 0.0
) -> Ratio:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else empty,
    }


@dataclass(frozen=True)
class _Evidence:
    hits: int
    predicted: int
    gold: int
    exact: bool

    def scores(self) -> dict[str, Ratio]:
        empty = float(self.exact and self.gold == self.predicted == 0)
        return {
            "precision": _ratio(self.hits, self.predicted, empty=empty),
            "recall": _ratio(self.hits, self.gold, empty=empty),
            "f1": _ratio(2 * self.hits, self.predicted + self.gold, empty=empty),
        }
