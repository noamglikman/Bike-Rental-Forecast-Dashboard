
from pathlib import Path

from data import (
    load_hourly_data,
    add_timestamp,
    split_by_period,
)
from models.baseline import SeasonalBaseline
from evaluation import calculate_mae, calculate_rmse


def main():
    # Load and split the dataset chronologically.
    df = add_timestamp(load_hourly_data())
    train, validation, test = split_by_period(df)

    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Test rows: {len(test)}")

    # Fit the model using training data only.
    model = SeasonalBaseline().fit(train)

    print("\nSeasonal lookup table:")
    print(model.lookup_table.to_string(index=False))

    print(f"\nGlobal training mean: {model.global_mean:.2f}")

    # Evaluate without updating the model.
    for name, period in [
        ("Validation", validation),
        ("Test", test),
    ]:
        predictions = model.predict(period)
        actual = period["cnt"].to_numpy()

        mae = calculate_mae(actual, predictions)
        rmse = calculate_rmse(actual, predictions)

        print(f"\n{name} results:")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")

    # Save the training-only lookup table.
    output_path = Path("outputs/baseline_lookup.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.lookup_table.to_csv(output_path, index=False)

    print(f"\nLookup table saved to: {output_path}")


if __name__ == "__main__":
    main()
