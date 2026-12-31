from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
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

    def test_csv_duplicate_revenue_is_rejected_before_report(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                "month,revenue,revenue,orders,customers,ad_spend,support_tickets\n"
                "Jan-26,100,100,10,10,5,1\n"
                "Feb-26,110,80,10,10,5,1\n",
                encoding="utf-8",
            )
            output = Path(directory) / "report.txt"
            output.write_text("previous report\n", encoding="utf-8")
            with patch.object(workflow, "DATA_PATH", path), patch.object(workflow, "OUTPUT_PATH", output):
                with self.assertRaisesRegex(SystemExit, "KPI input error: Duplicate column names: 'revenue'"):
                    workflow.main()
            self.assertEqual("previous report\n", output.read_text(encoding="utf-8"))

    def test_csv_duplicate_month_and_quoted_column_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                '\ufeff\n  \n"month","revenue",month,revenue,orders,customers,ad_spend,support_tickets\n'
                'Jan-26,100,Jan-26,100,10,10,5,1\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate column names: 'month', 'revenue'"):
                workflow.load_data(path)

    def test_csv_distinct_quoted_header_metadata_and_bom_are_accepted(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                '\ufeff\n  \n"month","revenue",orders,customers,ad_spend,support_tickets,"source, note",revenue.1\n'
                'Jan-26,100,10,10,5,1,"source A",100\n'
                'Feb-26,110,10,10,5,1,"source A",80\n',
                encoding="utf-8",
            )
            frame = workflow.load_data(path)
            self.assertEqual(["source A", "source A"], frame["source, note"].tolist())
            self.assertIn("Revenue: $110 (10.0% MoM)", workflow.make_report(frame))
            self.assertEqual([100, 80], frame["revenue.1"].tolist())

    def test_csv_duplicate_optional_header_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                "month,revenue,orders,customers,ad_spend,support_tickets,source,source\n"
                "Jan-26,100,10,10,5,1,A,B\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate column names: 'source'"):
                workflow.load_data(path)

    def test_short_record_cannot_shift_counts_into_revenue(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                "month,revenue,orders,customers,ad_spend,support_tickets,source_id\n"
                "Jan-26,1000,100,90,60,15,42\n"
                "Feb-26,110,95,70,16,42\n",
                encoding="utf-8",
            )
            output = Path(directory) / "report.txt"
            output.write_bytes(b"previous report\n")
            with patch.object(workflow, "DATA_PATH", path), patch.object(workflow, "OUTPUT_PATH", output):
                with self.assertRaisesRegex(SystemExit, "KPI input error: .*record 2.*7 fields.*6"):
                    workflow.main()
            self.assertEqual(output.read_bytes(), b"previous report\n")

    def test_extra_fields_cannot_become_an_implicit_index(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            for rows in (
                "Jan-26,Feb-26,1000,100,90,60,15\nFeb-26,Mar-26,1100,110,95,70,16\n",
                "Jan-26,1000,100,90,60,15\nFeb-26,1100,110,95,70,16,\n",
            ):
                path.write_text(
                    "month,revenue,orders,customers,ad_spend,support_tickets\n" + rows,
                    encoding="utf-8",
                )
                with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "Expected 6 fields"):
                    workflow.load_data(path)

    def test_quoted_multiline_and_explicit_empty_metadata_are_valid(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                '\ufeff\n  \nmonth,revenue,orders,customers,ad_spend,support_tickets,note\n'
                'Jan-26,100,10,10,5,1,"two, lines\nand ""quotes"""\n'
                '\nFeb-26,110,10,10,5,1,\n',
                encoding="utf-8",
            )
            frame = workflow.load_data(path)
            self.assertEqual(frame.loc[0, "note"], 'two, lines\nand "quotes"')
            self.assertTrue(pd.isna(frame.loc[1, "note"]))
            self.assertIn("Revenue: $110 (10.0% MoM)", workflow.make_report(frame))

    def test_explicit_empty_metric_still_uses_metric_validation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                "month,revenue,orders,customers,ad_spend,support_tickets\n"
                "Feb-26,,110,95,70,16\n",
                encoding="utf-8",
            )
            frame = workflow.load_data(path)
            with self.assertRaisesRegex(ValueError, "Nonfinite or nonnumeric revenue for Feb-26"):
                workflow.make_report(frame)

    def test_header_only_csv_still_reports_no_observations(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            self.sample.head(0).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "No monthly KPI observations"):
                workflow.make_report(workflow.load_data(path))

    def test_dataframe_duplicate_names_have_clear_error(self):
        for name in ("month", "revenue", "orders", "revenue_mom_pct"):
            frame = pd.concat([self.sample, self.sample[["revenue"]].rename(columns={"revenue": name})], axis=1)
            if name == "revenue_mom_pct":
                frame = pd.concat([frame, frame[[name]]], axis=1)
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, f"Duplicate column names: '{name}'"
            ):
                workflow.make_report(frame)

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
