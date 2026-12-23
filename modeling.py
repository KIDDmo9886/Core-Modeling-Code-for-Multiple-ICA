from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FiveTOneCFeatureBuilder


@dataclass
class DatasetSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


class AdaptiveMetaRegressor:
    """Select a Meta-MLP, ridge stack, or the strongest OOF base model."""

    def __init__(self, base_model_names: list[str], target_count: int, random_seed: int):
        self.base_model_names = base_model_names
        self.target_count = target_count
        self.random_seed = random_seed
        self.selected_name_: str | None = None
        self.models_: dict[str, Pipeline] = {}
        self.cv_scores_: dict[str, float] = {}

    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "AdaptiveMetaRegressor":
        candidates: dict[str, Pipeline] = {
            "MetaMLP": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        MLPRegressor(
                            hidden_layer_sizes=(32, 16),
                            activation="relu",
                            alpha=1e-2,
                            learning_rate_init=5e-4,
                            max_iter=1400,
                            early_stopping=True,
                            validation_fraction=0.15,
                            n_iter_no_change=60,
                            random_state=self.random_seed + 100,
                        ),
                    ),
                ]
            ),
            "RidgeStack": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", RidgeCV(alphas=np.logspace(-5, 3, 40))),
                ]
            ),
        }
        folds = min(3, len(np.unique(groups)))
        splitter = GroupKFold(n_splits=folds)
        for name, candidate in candidates.items():
            fold_scores: list[float] = []
            for train_index, validation_index in splitter.split(x, y, groups):
                model = clone(candidate)
                model.fit(x[train_index], y[train_index])
                prediction = model.predict(x[validation_index])
                fold_scores.append(mean_squared_error(y[validation_index], prediction) ** 0.5)
            self.cv_scores_[name] = float(np.mean(fold_scores))

        for index, name in enumerate(self.base_model_names):
            start = index * self.target_count
            end = start + self.target_count
            self.cv_scores_[f"Base:{name}"] = float(mean_squared_error(y, x[:, start:end]) ** 0.5)

        self.selected_name_ = min(self.cv_scores_, key=self.cv_scores_.get)
        for name, candidate in candidates.items():
            fitted = clone(candidate)
            fitted.fit(x, y)
            self.models_[name] = fitted
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.selected_name_ is None:
            raise RuntimeError("AdaptiveMetaRegressor is not fitted.")
        if self.selected_name_.startswith("Base:"):
            base_name = self.selected_name_.split(":", 1)[1]
            index = self.base_model_names.index(base_name)
            start = index * self.target_count
            return x[:, start : start + self.target_count]
        return self.models_[self.selected_name_].predict(x)


def build_groups(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing group columns: {missing}")
    return frame[columns].astype(str).agg("::".join, axis=1).to_numpy()


def grouped_split(
    frame: pd.DataFrame,
    groups: np.ndarray,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> DatasetSplit:
    if not np.isclose(train_ratio + validation_ratio + test_ratio, 1.0):
        raise ValueError("Train, validation, and test ratios must sum to 1.")
    all_indices = np.arange(len(frame))
    outer = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_seed)
    train_validation, test = next(outer.split(all_indices, groups=groups))

    relative_validation = validation_ratio / (train_ratio + validation_ratio)
    inner = GroupShuffleSplit(
        n_splits=1, test_size=relative_validation, random_state=random_seed + 1
    )
    inner_train, inner_validation = next(
        inner.split(train_validation, groups=groups[train_validation])
    )
    train = train_validation[inner_train]
    validation = train_validation[inner_validation]
    return DatasetSplit(train=train, validation=validation, test=test)


def transform_targets(values: np.ndarray, mode: str) -> np.ndarray:
    if mode == "log1p":
        if np.nanmin(values) < 0:
            raise ValueError("log1p target transform requires non-negative concentrations.")
        return np.log1p(values)
    if mode == "none":
        return values
    raise ValueError(f"Unsupported target transform: {mode}")


def inverse_targets(
    values: np.ndarray, mode: str, transformed_upper: np.ndarray | None = None
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    upper = (
        np.asarray(transformed_upper, dtype=float)
        if transformed_upper is not None
        else np.full(values.shape[-1], 20.0)
    )
    bounded = np.clip(values, 0.0, upper)
    if mode == "log1p":
        return np.expm1(bounded)
    if mode == "none":
        return bounded
    raise ValueError(f"Unsupported target transform: {mode}")


def build_base_models(random_seed: int) -> dict[str, object]:
    models: dict[str, object] = {
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=350,
                        min_samples_leaf=2,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "MLP": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(96, 48),
                        activation="relu",
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        max_iter=800,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=35,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
    }

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    MultiOutputRegressor(
                        XGBRegressor(
                            n_estimators=350,
                            max_depth=5,
                            learning_rate=0.035,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            objective="reg:squarederror",
                            n_jobs=-1,
                            random_state=random_seed,
                        )
                    ),
                ),
            ]
        )
    except ImportError:
        models["ExtraTreesFallback"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=350,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=random_seed,
                    ),
                ),
            ]
        )

    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    MultiOutputRegressor(
                        LGBMRegressor(
                            n_estimators=350,
                            num_leaves=24,
                            learning_rate=0.035,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            verbosity=-1,
                            n_jobs=-1,
                            random_state=random_seed,
                        )
                    ),
                ),
            ]
        )
    except ImportError:
        if "ExtraTreesFallback" not in models:
            models["ExtraTreesFallback"] = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=350,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=random_seed,
                        ),
                    ),
                ]
            )
    return models


def fit_stacking(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    random_seed: int,
    cv_folds: int,
) -> tuple[dict[str, object], AdaptiveMetaRegressor, np.ndarray]:
    base_models = build_base_models(random_seed)
    unique_groups = np.unique(groups)
    folds = min(cv_folds, len(unique_groups))
    if folds < 2:
        raise ValueError("At least two independent Sample_ID groups are required.")

    oof_blocks = {name: np.zeros_like(y, dtype=float) for name in base_models}
    splitter = GroupKFold(n_splits=folds)
    for train_index, validation_index in splitter.split(x, y, groups):
        for name, model in base_models.items():
            fold_model = clone(model)
            fold_model.fit(x.iloc[train_index], y[train_index])
            oof_blocks[name][validation_index] = fold_model.predict(x.iloc[validation_index])

    meta_x = np.hstack([oof_blocks[name] for name in base_models])
    meta_model = AdaptiveMetaRegressor(
        base_model_names=list(base_models),
        target_count=y.shape[1],
        random_seed=random_seed,
    )
    meta_model.fit(meta_x, y, groups)

    for model in base_models.values():
        model.fit(x, y)
    return base_models, meta_model, meta_x


def predict_models(
    base_models: dict[str, object], meta_model: AdaptiveMetaRegressor, x: pd.DataFrame
) -> dict[str, np.ndarray]:
    predictions = {name: model.predict(x) for name, model in base_models.items()}
    meta_x = np.hstack([predictions[name] for name in base_models])
    predictions["Stacking"] = meta_model.predict(meta_x)
    return predictions


def metric_rows(
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    target_columns: list[str],
    split_name: str,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for model_name, prediction in predictions.items():
        for target_index, target_name in enumerate(target_columns):
            y_true = truth[:, target_index]
            y_pred = prediction[:, target_index]
            rows.append(
                {
                    "Split": split_name,
                    "Model": model_name,
                    "Target": target_name,
                    "R2": r2_score(y_true, y_pred),
                    "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
                    "MAE": mean_absolute_error(y_true, y_pred),
                }
            )
    return pd.DataFrame(rows)


def save_artifact(artifact: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: Path) -> dict:
    return joblib.load(path)
