# Week 2: Statistical analysis and trend identification

This analysis uses the unchanged **synthetic** Week 1 dataset, `../data/cleaned_hr_data.csv`. The 1,000 rows represent fictional employees.

From the repository root:

```sh
python -m pip install -r week_2/requirements.txt
python week_2/analysis.py
```

Use `--data` to supply a compatible file and `--out` to redirect outputs. The script validates the dataset and regenerates the Excel workbook, chart, JSON results and CSV quality summary. The Word report explains the methods, results, limitations and recommended follow-up.

- **Week_2_Report.docx:** report and chart interpretations.
- **Week_2_Analysis.xlsx:** descriptive statistics, department and overtime summaries, hire cohorts, observed and expected counts, hypothesis tests and anomaly/quality checks.
- **statistical_charts.png:** monthly income, department attrition and tenure distributions.
- **results.json / quality_summary.csv:** machine-readable results.
- **submission_description.txt:** description for the internship portal.

The data represents one synthetic snapshot. Hire cohorts are not dated exit trends, and associations are not causal.
