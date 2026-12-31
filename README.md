AI Decision-Support Workflow Automation

A lightweight Python project that demonstrates how structured business KPI data can be transformed into decision-oriented management summaries through an automated workflow.

The project simulates how analytics teams can automate recurring performance reviews by combining data processing, metric calculation, and structured reporting logic.

---

## Project Objective

In many organizations, analysts manually review business metrics and write recurring performance summaries for management.

This project demonstrates a simplified rule-based decision-support workflow (no external AI service) that:

- Loads structured KPI data  
- Computes trend and efficiency metrics  
- Detects notable performance signals  
- Generates a standardized management summary  

The goal is to illustrate how analytics workflows can reduce manual reporting effort and improve consistency in operational reviews.

---

## Workflow Overview

The pipeline follows a simple analytical workflow:

1. Load structured monthly business KPI data  
2. Calculate key performance indicators and efficiency metrics  
3. Identify business signals using rule-based logic  
4. Generate a structured management performance summary  

---

## Dataset

The sample dataset contains monthly business performance indicators, including:

- Revenue  
- Orders  
- Customers  
- Advertising Spend  
- Support Tickets  

Dataset location: `data/business_metrics.csv`

Every nonblank CSV record must have exactly as many fields as the header.
A short record can shift a count into the revenue column; an extra field
can cause a reader to treat the first column as an index. Both stop the
workflow before a report is written. Leave the delimiter in place for
empty optional metadata (for example, a trailing comma for a missing final
note). An explicitly empty KPI is still invalid. Quoted commas, multiline
fields and UTF-8 BOMs are supported. This shape check cannot detect a
misordered record that still has the expected number of fields.


---

## Key Features

- Automated KPI calculation  
- Month-over-month trend analysis  
- Rule-based business signal detection  
- Standardized management summary generation  
- Reproducible Python workflow  

---

## Tech Stack

- Python 3.10+  
- pandas  
- Jupyter Notebook  

---

## Project Structure


ai-decision-support-workflow/
│
├── data/
│ └── business_metrics.csv
│
├── src/
│ └── workflow.py
│
├── notebooks/
│ └── demo.ipynb
│
├── outputs/
│ └── sample_report.txt
│
├── README.md
└── requirements.txt


---

## How to Run

Install dependencies:


pip install -r requirements.txt


Run the workflow:


python src/workflow.py

Run regressions from the repository root with `python -m unittest discover -s tests`.
The demo notebook calls the same pipeline rather than reimplementing its calculations.


---

## Output

The script sorts `MMM-YY` labels (for example, `Feb-26`, with years 2000–2099) and reports the latest calendar month. Column names must be unique in CSV and DataFrame inputs; duplicate headers stop the workflow before pandas can silently rename them or select an ambiguous KPI. Each month must occur only once and all five KPI columns must contain finite numbers. Orders, customers, and support tickets must be nonnegative whole counts (including zero, not booleans). Invalid counts stop the workflow before reporting, with the metric and affected months in the error. MoM compares only to the immediately preceding calendar month. A missing month or nonpositive prior value makes the affected percentage change unavailable; it does not imply stability. Revenue and advertising spend can be signed: a negative baseline is not used to infer percentage growth or decline. If the previous month is adjacent and the dollar difference is finite, the report shows the revenue dollar change when the percentage is unavailable. Efficiency ratios require a positive denominator; a negative or zero revenue therefore suppresses ad spend as a share of revenue. Signals are deterministic rules, not evidence of causation or channel ROI.

Example output file:


outputs/sample_report.txt


The report includes:

- KPI performance overview  
- Business signal detection  
- Suggested management actions  

---

## Example Use Case

This workflow simulates how analytics teams can automate recurring business performance reporting.

Instead of manually reviewing spreadsheets and writing summaries, the system converts structured KPI data into a standardized decision-support report.

---

## Future Improvements

Potential extensions of this project include:

- Integrating LLM-based narrative summaries  
- Adding anomaly detection  
- Generating KPI visualization dashboards  
- Building automated reporting pipelines
