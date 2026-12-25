"""Held-out permutation importance for numeric prediction targets."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .dataset import AnalysisError
from .predictions import RANDOM_SEED, assess_model

PERMUTATION_REPEATS = 5


def score_importance(validation, columns, progress):
    increases = []
    for fold, (x, y, _, _, fitted) in enumerate(validation, start=1):
        progress(fold)
        increases.append(permutation_importance(
            fitted, x, y, scoring="neg_mean_absolute_error", n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_SEED, n_jobs=1,
        ).importances_mean)
    weights = [len(y) for _, y, _, _, _ in validation]
    return pd.Series(np.average(increases, axis=0, weights=weights), index=columns), pd.DataFrame(increases, columns=columns)


def feature_importance(frame: pd.DataFrame, target_column: str, top_n: int, *, notify, confirmed=frozenset()) -> tuple[dict, dict]:
    """Shuffle one column at a time and share out how much worse the predictions become.

    Return the evidence with the leading factors, and the review of the input columns.
    """
    validation, evidence, review = assess_model(frame, target_column, "feature_importance", notify=notify, confirmed=confirmed)
    if not evidence["validation_mae"] < evidence["baseline_mae"]:
        raise AnalysisError("The model did not beat the median baseline.")

    def progress(fold):
        notify({"event": "prediction_progress", "stage": "importance", "fold": fold, "folds": evidence["folds"], "rows": evidence["rows"],
                "available_rows": evidence["available_rows"], "target": target_column})

    raw, fold_scores = score_importance(validation, evidence["fields"], progress)
    positive = raw[raw > 0].sort_values(ascending=False, kind="stable")
    if positive.empty:
        raise AnalysisError("No column made the predictions worse when shuffled.")
    shares = positive / positive.sum()
    fold_maxima = fold_scores.max(axis=1)
    factors = [
        {
            "field": field,
            "share": float(share),
            "mae_increase": float(positive[field]),
            "positive_folds": int((fold_scores[field] > 0).sum()),
            "leading_folds": int(((fold_scores[field] == fold_maxima) & (fold_scores[field] > 0)).sum()),
        }
        for field, share in shares.head(top_n).items()
    ]
    other = shares.iloc[top_n:]
    return {**evidence, "factors": factors, "other": {"count": len(other), "share": float(other.sum())}}, review
