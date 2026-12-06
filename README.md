# HR Analytics & Employee Attrition Prediction System

## Week 1 — Data collection and preparation
Synthetic employee data (not real employees), generated with NumPy seed 42. Income is monthly INR; reference date is 2026-01-01.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python week_1/data_cleaning.py
jupyter notebook week_1/data_cleaning.ipynb
```
Run all notebook cells. The script overwrites generated CSV and audit files deterministically.

## Files
- `data/raw_hr_data.csv`: intentionally dirty source.
- `data/cleaned_hr_data.csv`: validated employee records.
- `week_1/data_cleaning.py`: commented generation, cleaning and assertions.
- `week_1/data_cleaning.ipynb`: executed notebook.
- `week_1/cleaning_audit.json`: issue counts.
- `week_1/summary_statistics.csv`, `department_summary.csv`: validation summaries.
- `week_1/Week_1_Report.docx`: submission report.
- `week_1/submission_description.txt`: portal description.

## Limitations
Synthetic relationships are designed, not observed. Unknown departments remain Unknown. Median imputation can distort distributions. For Week 4 split raw records by employee before fitting preprocessing on training data only. Do not use this project for actual employment decisions.

## Week 2: Statistical analysis

See the [Week 2 folder](week_2/) for the reproducible analysis, Word report, Excel workbook, and figures.

## Week 3: Data visualization and reporting

See the [Week 3 folder](week_3/) for the HR dashboard, charts, and report.

## Week 4: HR metrics and predictive analytics

See the [Week 4 folder](week_4/) for the attrition models, reproducible evaluation, and final report.
