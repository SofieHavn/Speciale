from __future__ import annotations

import pandas as pd


class PreparedDataset:
    """Container for an already-prepared image manifest and its taxonomy."""

    def __init__(self, df: pd.DataFrame, hierarchy_df: pd.DataFrame):
        self.df = df
        self.hierarchy_df = hierarchy_df
