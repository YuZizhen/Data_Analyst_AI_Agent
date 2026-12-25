"""Regression with explicit model selection and held-out results."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .candidates import review_candidates, review_counts
from .dataset import AnalysisError, column, numeric_column

MIN_VALID_ROWS = 30
MAX_MODEL_ROWS = 12_000
MAX_CATEGORIES = 64
VALIDATION_FOLDS = 3
RANDOM_SEED = 42
MODELS = {
    "decision_tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=4, random_state=RANDOM_SEED),
    "linear_regression": LinearRegression(),
    "ridge": Ridge(alpha=1.0, solver="lsqr"),
    "random_forest": RandomForestRegressor(
        n_estimators=64, max_features=0.5, max_depth=18, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=1,
    ),
}


def validation_partitions(frame, target, split, test_size, time_column):
    if split != "cross_validation" and not 0 < test_size < 1:
        raise AnalysisError("test_size must be between 0 and 1.")
    if split != "chronological" and time_column:
        raise AnalysisError("Use split='chronological' when specifying time_column.")
    evidence = {"split": split, "test_size": None if split == "cross_validation" else test_size,
                "split_seed": None if split == "chronological" else RANDOM_SEED}
    if split == "chronological":
        if not time_column or time_column == target.name:
            raise AnalysisError("Choose a date column distinct from the target for a chronological split.")
        raw_dates = column(frame, time_column).loc[target.index]
        if pd.api.types.is_numeric_dtype(raw_dates):
            raise AnalysisError("Convert the chronological split field to dates or ISO date text first.")
        dates = pd.to_datetime(raw_dates, format="mixed", errors="coerce", utc=True).dropna().sort_values(kind="stable")
        if len(dates) < MIN_VALID_ROWS or dates.nunique() < 2:
            raise AnalysisError(f"A chronological split needs {MIN_VALID_ROWS} rows with usable dates and at least two distinct dates.")
        counts = dates.value_counts(sort=False).sort_index().cumsum()
        choices = counts[counts.between(2, len(dates) - 2)]
        if choices.empty:
            raise AnalysisError("This date boundary leaves too few rows for training or testing. Adjust the test share or scope.")
        boundary = (choices - len(dates) * (1 - test_size)).abs().idxmin()
        train = dates[dates <= boundary]
        test = dates[dates > boundary]
        evidence.update(time_column=time_column, invalid_time_rows=len(target) - len(dates),
                        train_from=train.iloc[0].isoformat(), train_to=train.iloc[-1].isoformat(),
                        test_from=test.iloc[0].isoformat(), test_to=test.iloc[-1].isoformat())
        train, test = target.loc[train.index], target.loc[test.index]
    elif split == "random":
        test_count = int(np.ceil(len(target) * test_size))
        if min(test_count, len(target) - test_count) < 2:
            raise AnalysisError("Leave at least two records in each of the train and test sets.")
        train, test = train_test_split(target, test_size=test_size, random_state=RANDOM_SEED)
    else:
        if len(target) > MAX_MODEL_ROWS:
            target = target.sample(MAX_MODEL_ROWS, random_state=RANDOM_SEED)
        folds = KFold(n_splits=VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        return [(target.iloc[train], target.iloc[test]) for train, test in folds.split(target)], evidence, target

    if len(train) + len(test) > MAX_MODEL_ROWS:
        test_limit = min(len(test), max(2, round(MAX_MODEL_ROWS * len(test) / (len(train) + len(test)))))
        train_limit = min(len(train), MAX_MODEL_ROWS - test_limit)
        train, test = train.sample(train_limit, random_state=RANDOM_SEED), test.sample(test_limit, random_state=RANDOM_SEED)
    return [(train, test)], evidence, pd.concat([train, test])


def encoded_frame(values, index, numeric, categorical):
    return pd.DataFrame({
        **{name: values[name].loc[index].astype(float) for name in numeric},
        **{name: ("value:" + values[name].loc[index].astype("string")).fillna("missing").astype(object) for name in categorical},
    }, index=index)


def assess_model(
    frame, target_column, method, *, notify, confirmed=frozenset(),
    model="random_forest", split="cross_validation", test_size=0.2, time_column=None, inputs=None,
):
    """Train and test a model. Return the tested folds, the evidence and the review of the input columns.

    notify receives progress events.
    """
    target = numeric_column(frame, target_column).dropna()
    available_rows = len(target)
    if available_rows < MIN_VALID_ROWS:
        raise AnalysisError(
            f"Prediction needs at least {MIN_VALID_ROWS} usable target rows. The working data have {available_rows}."
        )
    if target.nunique() < 2:
        raise AnalysisError("The numeric target must vary across rows.")
    notify({"event": "candidate_review", "stage": "start", "tool": method, "target": target_column})
    review = review_candidates(frame, target_column, target, None if inputs is None else list(inputs), method=method, confirmed=confirmed)
    notify({"event": "candidate_review", "stage": "reviewed", "tool": method, "target": target_column, "counts": review_counts(review.evidence)})
    values = review.values
    if not values:
        raise AnalysisError("No eligible input columns in the working data.")
    numeric = [row["field"] for row in review.evidence["fields"] if row["status"] == "included" and row["kind"] == "numeric"]
    categorical = [name for name in values if name not in numeric]
    if inputs is not None:
        if not inputs or set(inputs) != set(values):
            excluded = ", ".join(sorted(set(inputs) - set(values)))
            raise AnalysisError(f"Use only eligible inputs. Unusable supplied fields: {excluded or '(none)'}."
                                " Review the fields or provide other known values before estimating.")
        for name in numeric:
            try:
                value = float(inputs[name])
            except (TypeError, ValueError) as error:
                raise AnalysisError(f"Supply a numeric value for {name}.") from error
            if not np.isfinite(value):
                raise AnalysisError(f"Supply a finite numeric value for {name}.")
    partitions, details, used_target = validation_partitions(frame, target, split, test_size, time_column)
    if any(train.nunique() < 2 for train, _ in partitions):
        raise AnalysisError("Training target values do not vary in at least one split.")
    features = encoded_frame(values, used_target.index, numeric, categorical)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(imputer, StandardScaler()) if model in {"linear_regression", "ridge"} else imputer, numeric),
        ("categorical", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=2, max_categories=MAX_CATEGORIES), categorical),
    ])
    pipeline = make_pipeline(preprocess, clone(MODELS[model]))
    sampled = len(used_target) < available_rows - details.get("invalid_time_rows", 0)

    def progress(stage, fold=None):
        notify({
            "event": "prediction_progress", "stage": stage, "fold": fold, "folds": len(partitions),
            "rows": len(used_target), "available_rows": available_rows, "target": target_column,
            "model": model, "split": split, "sampled": sampled,
        })

    validation, scores = [], []
    for fold, (train, test) in enumerate(partitions, start=1):
        progress("fit", fold)
        x_test = features.loc[test.index]
        fitted = clone(pipeline).fit(features.loc[train.index], train)
        predicted = fitted.predict(x_test)
        baseline = float(train.median())
        mae = float(mean_absolute_error(test, predicted))
        baseline_mae = float(mean_absolute_error(test, np.full(len(test), baseline)))
        validation.append((x_test, test, mae, baseline_mae, fitted))
        scores.append({"fold": fold, "train_rows": len(train), "test_rows": len(test), "model_mae": mae,
                       "baseline_value": baseline, "baseline_mae": baseline_mae,
                       "rmse": float(np.sqrt(mean_squared_error(test, predicted))),
                       "r2": float(r2_score(test, predicted)) if test.nunique() > 1 else None})

    weights = [score["test_rows"] for score in scores]
    evidence = {
        "target": target_column, "rows": len(used_target), "available_rows": available_rows,
        "sample_seed": RANDOM_SEED if sampled else None, "folds": len(partitions), "fields": list(features.columns),
        "model": model, "model_params": MODELS[model].get_params(),
        "validation_mae": float(np.average([score["model_mae"] for score in scores], weights=weights)),
        "baseline_mae": float(np.average([score["baseline_mae"] for score in scores], weights=weights)),
        "baseline_wins": sum(score["model_mae"] < score["baseline_mae"] for score in scores),
        "split_details": details, "scores": scores,
        "preprocessing": {"numeric_imputation": "median", "numeric_standardization": model in {"linear_regression", "ridge"},
                          "category_encoding": "one_hot", "max_categories": MAX_CATEGORIES, "fit_scope": "training_only"},
    }
    if inputs is not None:
        train = partitions[0][0]
        fitted = validation[0][-1]
        if split == "cross_validation":
            progress("refit")
            train = used_target
            fitted = clone(pipeline).fit(features, train)
        encoder = fitted.named_steps["columntransformer"].named_transformers_["categorical"]
        unseen = [name for name, known in zip(categorical, encoder.categories_ if categorical else ())
                  if f"value:{str(inputs[name]).strip()}" not in known]
        row = pd.DataFrame([{
            **{name: float(inputs[name]) for name in numeric},
            **{name: f"value:{str(inputs[name]).strip()}" for name in categorical},
        }], columns=features.columns)
        evidence["estimate"] = {"value": float(fitted.predict(row)[0]), "inputs": inputs,
                                "unseen_categories": unseen, "training_rows": len(train)}
    return validation, evidence, review.evidence
