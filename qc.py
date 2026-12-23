from __future__ import annotations

import numpy as np
import pandas as pd


def corrected_signals(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    direction = config["signal_direction"]
    gray_max = float(config.get("gray_max", 255.0))
    for column in config["signal_columns"]:
        raw = pd.to_numeric(frame[column], errors="coerce")
        background_name = f"{column}_Background"
        background = (
            pd.to_numeric(frame[background_name], errors="coerce")
            if background_name in frame.columns
            else None
        )
        if direction == "higher_is_stronger":
            value = raw - background if background is not None else raw
        elif direction == "lower_is_stronger":
            value = background - raw if background is not None else gray_max - raw
        else:
            raise ValueError(f"Unsupported signal_direction: {direction}")
        result[column] = value.clip(lower=0)
    return result


def build_qc_report(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    signals = corrected_signals(frame, config)
    qc = pd.DataFrame(index=frame.index)
    qc["QC_MissingSignal"] = signals.isna().any(axis=1)

    c_min = config.get("qc", {}).get("c_min")
    qc["QC_CBelowMinimum"] = (
        signals["C"] < float(c_min) if c_min is not None else False
    )

    cv_limit = config.get("qc", {}).get("replicate_cv_max")
    qc["QC_ReplicateCV"] = False
    group_columns = [c for c in config["group_columns"] if c in frame.columns]
    if cv_limit is not None and group_columns:
        group_key = frame[group_columns].astype(str).agg("::".join, axis=1)
        means = signals.groupby(group_key).transform("mean").abs()
        stds = signals.groupby(group_key).transform("std")
        group_sizes = group_key.map(group_key.value_counts())
        cv = stds / means.where(means > 1e-12)
        qc["QC_ReplicateCV"] = (cv.max(axis=1) > float(cv_limit)) & (group_sizes > 1)

    tolerance = config.get("qc", {}).get("position_tolerance")
    qc["QC_PositionShift"] = False
    position_columns = [
        c for c in config.get("position_columns", []) if c in frame.columns
    ]
    if tolerance is not None and position_columns:
        positions = frame[position_columns].apply(pd.to_numeric, errors="coerce")
        reference = positions.median(axis=0)
        qc["QC_PositionShift"] = positions.sub(reference).abs().gt(float(tolerance)).any(axis=1)

    flag_columns = [column for column in qc.columns if column.startswith("QC_")]
    qc["QC_PASS"] = ~qc[flag_columns].any(axis=1)
    return qc

