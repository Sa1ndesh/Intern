# Week 3: Workforce Signals dashboard

Open **dashboard.html** in your browser after downloading it. It runs offline, uses no external assets or network calls, and contains only aggregates from the **fictional** Week 1 HR dataset. A repository file preview may show source rather than run the dashboard: download the HTML first.

## Using the dashboard

- Start with all departments. The cards show headcount, marked departures, attrition rate and median monthly pay.
- Change **Department** to update the cards, overtime and hire-cohort charts. The department comparison stays global and highlights the selection. **Reset filter** returns to the overall view.
- Bar scales are held constant across filters within each chart, and the rate labels include departures / employees. Dashed outlines flag groups with fewer than 20 records.
- Hire cohorts are groups of people hired in a period. The plot does **not** measure departures over time. Differences are descriptive, and no causal or employment decision should be based on simulated records.

## Reproduce

From the repository root, run `python week_3/build_dashboard.py` using Python 3.9 or newer. The script reads `data/cleaned_hr_data.csv`, cross-checks totals against `week_2/results.json` when present, and embeds the aggregates in the reusable `dashboard.template.html`. No packages are required.

The report, **Week_3_Report.docx**, explains the chart choices, baseline findings, and recommended follow-up. **submission_description.txt** contains the accompanying portal description.
