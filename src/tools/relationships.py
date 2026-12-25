"""Rank the columns of a table by how closely they move with a numeric column."""

from math import isfinite, sqrt

import pandas as pd

from .candidates import review_candidates, review_counts
from .dataset import AnalysisError, numeric_column


def rank_relationships(frame: pd.DataFrame, target_column: str, top_n: int, *, confirmed=frozenset()) -> tuple[dict, dict]:
    """Rank numeric columns by |Pearson r| and text columns separately by eta. Return the ranking and the review of the columns."""
    target = numeric_column(frame, target_column)
    if target.nunique() < 2:
        raise AnalysisError("The numeric target must vary across rows.")
    review = review_candidates(frame, target_column, target, None, method="rank_relationships", confirmed=confirmed)
    numeric = []
    categorical = []
    for field in review.evidence["fields"]:
        name = field["field"]
        if name not in review.values:
            continue
        candidate = review.values[name].dropna()
        values = target.loc[candidate.index]
        if field["kind"] == "numeric":
            r = candidate.corr(values)
            if isfinite(r):
                numeric.append({"field": name, "r": float(r), "rows": len(candidate)})
            else:
                review.skip_uncomputable(name)
            continue
        groups = values.groupby(candidate, observed=True).agg(["size", "mean"])
        between = (groups["size"] * (groups["mean"] - values.mean()).pow(2)).sum()
        total = (values - values.mean()).pow(2).sum()
        if total > 0 and isfinite(total) and isfinite(between):
            categorical.append({"field": name, "eta": sqrt(min(between / total, 1.0)), "rows": len(values), "groups": len(groups)})
        else:
            review.skip_uncomputable(name)

    numeric.sort(key=lambda item: abs(item["r"]), reverse=True)
    categorical.sort(key=lambda item: item["eta"], reverse=True)
    return {
        "target": target_column, "rows": len(frame), "candidate_count": len(review.evidence["fields"]),
        "skipped_count": len(review.evidence["fields"]) - review_counts(review.evidence)["included"],
        "numeric": numeric[:top_n], "categorical": categorical[:top_n],
    }, review.evidence
