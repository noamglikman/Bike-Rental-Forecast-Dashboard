
import pandas as pd


class SeasonalBaseline:
    """Predict rental counts using training-only seasonal averages."""

    def __init__(self):
        self.lookup_table = None
        self.global_mean = None

    def fit(self, train_df):
        required = {"hr", "workingday", "cnt"}

        if not required.issubset(train_df.columns):
            raise ValueError("Missing required training columns.")

        if train_df.empty:
            raise ValueError("Training data cannot be empty.")

        self.lookup_table = (
            train_df.groupby(["hr", "workingday"])["cnt"]
            .agg(["mean", "count"])
            .reset_index()
        )

        self.global_mean = float(train_df["cnt"].mean())

        return self

    def predict(self, df):
        if self.lookup_table is None:
            raise RuntimeError("The model must be fitted first.")

        required = {"hr", "workingday"}

        if not required.issubset(df.columns):
            raise ValueError("Missing required prediction columns.")

        lookup = self.lookup_table.set_index(
            ["hr", "workingday"]
        )["mean"]

        keys = pd.MultiIndex.from_frame(
            df[["hr", "workingday"]]
        )

        predictions = lookup.reindex(keys).fillna(
            self.global_mean
        )

        return predictions.to_numpy(dtype=float)
