import unittest
import numpy as np
import pandas as pd

import forecast


class TestForecast(unittest.TestCase):
    def test_forecast_table_length_and_no_nans(self) -> None:
        daily = forecast.load_daily_revenue()
        train, test, df = forecast.build_forecast_table(daily, test_days=forecast.TEST_DAYS)

        self.assertEqual(len(test), 30)
        self.assertEqual(len(df), 30)
        self.assertEqual(len(train) + len(test), len(daily))

        required_cols = [
            "date",
            "actual",
            "pred_baseline_shift7",
            "pred_rolling_7",
            "pred_rolling_14",
            "abs_error_baseline_shift7",
            "abs_error_rolling_7",
            "abs_error_rolling_14",
        ]
        for col in required_cols:
            self.assertIn(col, df.columns)
            self.assertFalse(df[col].isna().any(), f"Обнаружен NaN в столбце {col}")

    def test_no_future_leakage_in_rolling_models(self) -> None:
        daily = forecast.load_daily_revenue()
        _, _, base_df = forecast.build_forecast_table(daily, test_days=forecast.TEST_DAYS)

        # Искусственно меняем последний день и проверяем, что прогнозы всех предыдущих дней не изменились,
        # а прогноз самого последнего дня также не зависит от своего собственного факта.
        perturbed = daily.copy()
        perturbed.iloc[-1] = perturbed.iloc[-1] * 10 + 123_456
        _, _, perturbed_df = forecast.build_forecast_table(perturbed, test_days=forecast.TEST_DAYS)

        for col in ["pred_baseline_shift7", "pred_rolling_7", "pred_rolling_14"]:
            np.testing.assert_allclose(
                base_df[col].to_numpy(),
                perturbed_df[col].to_numpy(),
                rtol=0,
                atol=1e-9,
                err_msg=f"Обнаружена утечка текущего/будущего значения в {col}",
            )

    def test_mae_reproducible_from_saved_csv(self) -> None:
        df = pd.read_csv(forecast.FORECAST_CSV_PATH)
        self.assertEqual(len(df), 30)
        self.assertFalse(df.isna().any().any())

        for model_suffix in ["baseline_shift7", "rolling_7", "rolling_14"]:
            recomputed = float(np.mean(np.abs(df["actual"] - df[f"pred_{model_suffix}"])))
            from_abs_col = float(df[f"abs_error_{model_suffix}"].mean())
            self.assertAlmostEqual(recomputed, from_abs_col, places=6)


if __name__ == "__main__":
    unittest.main()
