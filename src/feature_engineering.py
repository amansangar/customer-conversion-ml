"""Feature engineering for customer conversion modelling."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_feature_engineering(features: pd.DataFrame) -> pd.DataFrame:
    """Add simple, reproducible derived features."""
    engineered = features.copy()

    if "pdays" in engineered.columns:
        engineered["was_previously_contacted"] = (
            pd.to_numeric(engineered["pdays"], errors="coerce").fillna(999) != 999
        ).astype(int)

    if {"campaign", "previous"}.issubset(engineered.columns):
        campaign = pd.to_numeric(engineered["campaign"], errors="coerce").fillna(0)
        previous = pd.to_numeric(engineered["previous"], errors="coerce").fillna(0)
        engineered["contact_intensity"] = campaign + previous

    if "campaign" in engineered.columns:
        campaign = pd.to_numeric(engineered["campaign"], errors="coerce").fillna(0)
        engineered["campaign_high"] = (campaign >= 3).astype(int)

    if "age" in engineered.columns:
        age = pd.to_numeric(engineered["age"], errors="coerce")
        engineered["age_band"] = pd.cut(
            age,
            bins=[-np.inf, 29, 44, 59, np.inf],
            labels=["under_30", "30_to_44", "45_to_59", "60_plus"],
        ).astype(str)
        engineered.loc[age.isna(), "age_band"] = "unknown"

    if "poutcome" in engineered.columns:
        engineered["previous_campaign_success"] = (
            engineered["poutcome"].astype(str).str.lower() == "success"
        ).astype(int)

    return engineered
