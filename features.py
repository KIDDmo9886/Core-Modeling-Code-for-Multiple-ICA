from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FiveTOneCFeatureBuilder:
    signal_columns: list[str]
    target_columns: list[str]
    position_columns: list[str]
    signal_direction: str = "higher_is_stronger"
    gray_max: float = 255.0
    blank_quantile: float = 0.95
    epsilon: float = 1e-9
    blank_reference_: dict[str, float] = field(default_factory=dict)
    position_reference_: dict[str, float] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)

    def fit(self, frame: pd.DataFrame) -> "FiveTOneCFeatureBuilder":
        self._validate_signal_columns(frame)
        signals = self._correct_signals(frame)
        blank_mask = self._blank_mask(frame)
        reference_rows = signals.loc[blank_mask] if blank_mask.any() else signals

        for column in self.signal_columns:
            values = reference_rows[column].dropna()
            if values.empty:
                raise ValueError(f"Cannot estimate blank reference for {column}.")
            if blank_mask.any():
                value = values.median()
            else:
                value = values.quantile(self.blank_quantile)
            self.blank_reference_[column] = float(value)

        available_positions = [c for c in self.position_columns if c in frame.columns]
        position_rows = frame.loc[blank_mask] if blank_mask.any() else frame
        for column in available_positions:
            values = pd.to_numeric(position_rows[column], errors="coerce").dropna()
            if not values.empty:
                self.position_reference_[column] = float(values.median())

        features = self.transform(frame)
        self.feature_names_ = list(features.columns)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.blank_reference_:
            raise RuntimeError("Feature builder must be fitted before transform().")
        self._validate_signal_columns(frame)
        signal = self._correct_signals(frame)
        result: dict[str, Any] = {}

        for column in self.signal_columns:
            result[f"signal_{column}"] = signal[column]
            result[f"log_signal_{column}"] = np.log1p(signal[column].clip(lower=0))

        t_columns = self.signal_columns[:5]
        c_column = self.signal_columns[5]
        c = signal[c_column]
        safe_c = self._safe_denominator(c)

        for t_column in t_columns:
            t = signal[t_column]
            safe_t = self._safe_denominator(t)
            t0 = self.blank_reference_[t_column]
            result[f"ratio_{t_column}_{c_column}"] = t / safe_c
            result[f"difference_{t_column}_{c_column}"] = t - c
            result[f"relative_difference_{t_column}_{c_column}"] = (t - c) / safe_c
            result[f"attenuation_{t_column}"] = (t0 - t) / max(abs(t0), self.epsilon)
            result[f"interaction_{t_column}_{c_column}"] = t * c
            result[f"inverse_ratio_{c_column}_{t_column}"] = c / safe_t

        for index, left in enumerate(t_columns):
            for right in t_columns[index + 1 :]:
                result[f"competition_ratio_{left}_{right}"] = (
                    signal[left] / self._safe_denominator(signal[right])
                )

        t_sum = signal[t_columns].sum(axis=1)
        result["T_sum"] = t_sum
        result["T_mean"] = signal[t_columns].mean(axis=1)
        result["T_std"] = signal[t_columns].std(axis=1, ddof=0)
        result["T_sum_over_C"] = t_sum / safe_c
        c0 = self.blank_reference_[c_column]
        result["C_compensation"] = (c - c0) / max(abs(c0), self.epsilon)

        for column, reference in self.position_reference_.items():
            if column in frame.columns:
                current = pd.to_numeric(frame[column], errors="coerce")
                result[f"position_shift_{column}"] = current - reference

        features = pd.DataFrame(result, index=frame.index)
        return features.replace([np.inf, -np.inf], np.nan)

    def _correct_signals(self, frame: pd.DataFrame) -> pd.DataFrame:
        corrected = pd.DataFrame(index=frame.index)
        for column in self.signal_columns:
            raw = pd.to_numeric(frame[column], errors="coerce")
            background_name = f"{column}_Background"
            background = (
                pd.to_numeric(frame[background_name], errors="coerce")
                if background_name in frame.columns
                else None
            )
            if self.signal_direction == "higher_is_stronger":
                value = raw - background if background is not None else raw
            elif self.signal_direction == "lower_is_stronger":
                value = background - raw if background is not None else self.gray_max - raw
            else:
                raise ValueError(
                    "signal_direction must be 'higher_is_stronger' or 'lower_is_stronger'."
                )
            corrected[column] = value.clip(lower=0)
        return corrected

    def _blank_mask(self, frame: pd.DataFrame) -> pd.Series:
        if not all(column in frame.columns for column in self.target_columns):
            return pd.Series(False, index=frame.index)
        targets = frame[self.target_columns].apply(pd.to_numeric, errors="coerce")
        return targets.fillna(np.inf).eq(0).all(axis=1)

    def _safe_denominator(self, values: pd.Series) -> pd.Series:
        numeric = values.astype(float)
        return numeric.where(numeric.abs() > self.epsilon, self.epsilon)

    def _validate_signal_columns(self, frame: pd.DataFrame) -> None:
        missing = [column for column in self.signal_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing signal columns: {missing}")
