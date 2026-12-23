from io import StringIO
import unittest
from unittest.mock import patch
import contextlib

import pandas as pd

from src import workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.sample = workflow.load_data(workflow.DATA_PATH)

    def test_sample_and_main(self):
        expected = workflow.make_report(self.sample)
        self.assertIn("Monthly Performance Summary for Feb-26", expected)
        self.assertIn("Revenue: $151,000 (1.7% MoM)", expected)
        self.assertIn("Orders: 2,940 (1.7% MoM)", expected)
        self.assertIn("Customers: 2,075 (1.2% MoM)", expected)
        self.assertIn("Marketing spend grew faster", expected)
        output = StringIO()
        with patch.object(workflow, "save_report") as save, contextlib.redirect_stdout(output):
            workflow.main()
        save.assert_called_once_with(expected, workflow.OUTPUT_PATH)
        self.assertEqual(expected + "\n", output.getvalue())

    def test_input_order_does_not_change_report(self):
        expected = workflow.make_report(self.sample)
        for frame in (self.sample.iloc[::-1], self.sample.sample(frac=1, random_state=42)):
            with self.subTest(frame=frame.index.tolist()):
                self.assertEqual(expected, workflow.make_report(frame))

    def test_year_boundary_is_adjacent(self):
        metrics = workflow.calculate_metrics(self.sample)
        self.assertAlmostEqual(metrics.loc[metrics["month"].eq("Jan-26"), "revenue_mom_pct"].item(),
                               (148500 - 142000) / 142000 * 100)

    def test_gap_does_not_become_a_month_over_month_comparison(self):
        frame = self.sample[self.sample["month"] != "Jan-26"]
        report = workflow.make_report(frame)
        self.assertIn("Revenue: $151,000 (MoM unavailable)", report)
        self.assertNotIn("(6.3% MoM)", report)
        self.assertNotIn("No warning rules triggered", report)
        self.assertEqual([], workflow.generate_flags(workflow.calculate_metrics(frame).iloc[-1]))

    def test_one_row_keeps_levels_without_false_stability(self):
        report = workflow.make_report(self.sample.tail(1))
        self.assertIn("Revenue: $151,000 (MoM unavailable)", report)
        self.assertIn("Average Order Value: $51.36", report)
        self.assertNotIn("No warning rules triggered", report)

    def test_zero_baseline_suppresses_only_affected_metrics_and_rule(self):
        self.sample.loc[self.sample["month"].eq("Jan-26"), "revenue"] = 0
        report = workflow.make_report(self.sample)
        self.assertIn("Revenue: $151,000 (MoM unavailable)", report)
        self.assertIn("Orders: 2,940 (1.7% MoM)", report)
        self.assertNotIn("inf%", report)
        self.assertNotIn("Marketing spend grew faster", report)
        self.assertIn("Customer growth was below 2%", report)

    def test_negative_revenue_baseline_does_not_reverse_direction(self):
        for current, delta in ((-50, "+$50.00"), (-150, "-$50.00"), (50, "+$150.00")):
            with self.subTest(current=current):
                frame = self.sample.tail(2).assign(revenue=[-100, current])
                report = workflow.make_report(frame)
                self.assertIn(f"Revenue: ${current} (MoM unavailable)", report)
                self.assertIn(f"Revenue change from the prior month: {delta}.", report)
                self.assertIn("a positive baseline", report)
                self.assertNotIn("Revenue declined", report)
                self.assertNotIn("Revenue shows strong", report)
                self.assertNotIn("Marketing spend grew faster", report)
                self.assertNotIn("weaker monetization", report)
                self.assertIn("Customer growth was below 2%", report)

    def test_negative_current_revenue_keeps_decline_from_positive_baseline(self):
        frame = self.sample.tail(2).assign(revenue=[100, -50])
        report = workflow.make_report(frame)
        self.assertIn("Revenue: $-50 (-150.0% MoM)", report)
        self.assertIn("Revenue declined", report)
        self.assertIn("Ad Spend as % of Revenue: unavailable", report)

    def test_negative_spend_baseline_does_not_trigger_comparison(self):
        frame = self.sample.tail(2).assign(ad_spend=[-100, -150])
        metrics = workflow.calculate_metrics(frame)
        self.assertTrue(pd.isna(metrics.iloc[-1]["ad_spend_mom_pct"]))
        self.assertNotIn("Marketing spend grew faster", workflow.make_report(frame))

    def test_no_dollar_change_across_a_gap(self):
        frame = self.sample.iloc[[0, -1]].assign(revenue=[-100, -50])
        self.assertNotIn("Revenue change from the prior month", workflow.make_report(frame))

    def test_zero_current_denominators_do_not_emit_infinity(self):
        self.sample.loc[self.sample["month"].eq("Feb-26"), ["revenue", "orders", "customers"]] = 0
        report = workflow.make_report(self.sample)
        self.assertIn("Revenue: $0 (-100.0% MoM)", report)
        self.assertIn("Average Order Value: unavailable", report)
        self.assertIn("Ad Spend as % of Revenue: unavailable", report)
        self.assertNotIn("inf", report)

    def test_duplicate_months_are_rejected(self):
        data = pd.concat([self.sample, self.sample.tail(1)])
        with self.assertRaisesRegex(ValueError, "Duplicate months: Feb-26"):
            workflow.make_report(data)

    def test_missing_columns_and_no_observations_are_rejected(self):
        for frame, message in (
            (self.sample.drop(columns="orders"), "Missing required columns: orders"),
            (self.sample.head(0), "No monthly KPI observations"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                workflow.make_report(frame)

    def test_invalid_values_are_rejected(self):
        for column, value, error in (
            ("month", "February-26", "Invalid month"),
            ("revenue", "no data", "Nonfinite or nonnumeric revenue"),
            ("revenue", float("inf"), "Nonfinite or nonnumeric revenue"),
            ("orders", None, "Nonfinite or nonnumeric orders"),
        ):
            data = self.sample.astype({column: object})
            data.loc[data.index[-1], column] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, error):
                workflow.make_report(data)

    def test_invalid_counts_identify_metric_and_month(self):
        for column in ("orders", "customers", "support_tickets"):
            for value in (-2, "2.5", True):
                data = self.sample.astype({column: object})
                data.loc[data["month"].eq("Jan-26"), column] = value
                with self.subTest(column=column, value=value):
                    with self.assertRaisesRegex(
                        ValueError, f"Expected nonnegative whole counts for {column}: Jan-26"
                    ):
                        workflow.make_report(data)

    def test_zero_and_whole_number_text_counts_are_accepted(self):
        data = self.sample.tail(2).assign(
            orders=["0", "2.0"], customers=["1.0", "0"], support_tickets=["0", "0"]
        )
        metrics = workflow.calculate_metrics(data)
        self.assertEqual([0, 2], metrics["orders"].tolist())
        self.assertEqual([1, 0], metrics["customers"].tolist())
        self.assertTrue(pd.isna(metrics.loc[0, "avg_order_value"]))
        self.assertTrue(pd.isna(metrics.loc[1, "customer_value"]))
        self.assertTrue(pd.isna(metrics.loc[1, "orders_mom_pct"]))
        self.assertEqual(0, metrics.loc[1, "support_tickets"])

    def test_rejected_input_leaves_report_untouched(self):
        invalid = self.sample.drop(columns="orders")
        with patch.object(workflow, "load_data", return_value=invalid), patch.object(workflow, "save_report") as save:
            with self.assertRaisesRegex(SystemExit, "KPI input error: Missing required columns"):
                workflow.main()
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
