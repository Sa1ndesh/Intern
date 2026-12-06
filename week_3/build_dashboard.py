"""Build the offline Week 3 dashboard from the unchanged cleaned Week 1 CSV."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from datetime import date

HERE = Path(__file__).resolve().parent
COHORTS = [(2005, 2014), (2015, 2019), (2020, 2025)]


def summarize(rows):
    n = len(rows)
    left = sum(row["Attrition"] == "Yes" for row in rows)
    return {"n": n, "left": left, "rate": left * 100 / n if n else None,
            "income": median(float(row["MonthlyIncome"]) for row in rows) if n else None,
            "tenure": median(int(row["YearsAtCompany"]) for row in rows) if n else None}


def build(source, reference):
    with source.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"EmployeeID","Department","Attrition","OverTime","MonthlyIncome","YearsAtCompany","HireDate"}
    assert rows and required <= rows[0].keys(), "Incorrect dataset schema"
    assert all(str(r[k]).strip() for r in rows for k in required), "Missing values"
    assert len({r["EmployeeID"] for r in rows}) == len(rows), "Duplicate employee IDs"
    assert all(r["Attrition"] in {"Yes","No"} and r["OverTime"] in {"Yes","No"} for r in rows), "Invalid labels"
    for row in rows:
        row["HireYear"] = date.fromisoformat(row["HireDate"]).year
        assert any(lo <= row["HireYear"] <= hi for lo,hi in COHORTS), "Unexpected hire year"
    totals = summarize(rows)
    dept_names = sorted(Counter(r["Department"] for r in rows))
    views = {"All departments": rows}
    views.update({d: [r for r in rows if r["Department"] == d] for d in dept_names})
    overview = {}
    for name, subset in views.items():
        overview[name] = {
            "kpi": summarize(subset),
            "overtime": [{"label": k, **summarize([r for r in subset if r["OverTime"] == k])} for k in ("Yes","No")],
            "cohorts": [{"label": f"{lo}–{hi}", **summarize([r for r in subset if lo <= r["HireYear"] <= hi])}
                        for lo,hi in COHORTS],
        }
        assert sum(x["n"] for x in overview[name]["cohorts"]) == len(subset)
    departments = sorted(({"label": d, **overview[d]["kpi"]} for d in dept_names),
                         key=lambda x: (-x["rate"], x["label"]))
    assert sum(x["left"] for x in departments) == totals["left"]
    if reference and reference.exists():
        old = json.loads(reference.read_text(encoding="utf-8"))
        assert (totals["n"],totals["left"]) == (old["overview"]["employees"],old["overview"]["departures"])
        old_dept = {r["Department"]:(r["Employees"],r["Departures"]) for r in old["departments"]}
        assert old_dept == {r["label"]:(r["n"],r["left"]) for r in departments}
        assert {r["OverTime"]:(r["Employees"],r["Departures"]) for r in old["overtime"]} == {
            r["label"]:(r["n"],r["left"]) for r in overview["All departments"]["overtime"]}
    return {"departments": departments, "views": overview}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data"/"cleaned_hr_data.csv")
    parser.add_argument("--reference", type=Path, default=HERE.parent/"week_2"/"results.json")
    parser.add_argument("--out", type=Path, default=HERE/"dashboard.html")
    args = parser.parse_args()
    data = build(args.data, args.reference)
    safe_json = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    html = (HERE/"dashboard.template.html").read_text(encoding="utf-8")
    assert html.count("__AGGREGATED_DATA__") == 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html.replace("__AGGREGATED_DATA__", safe_json), encoding="utf-8")
    print(f"{args.out}: {len(data['departments'])} departments, {data['views']['All departments']['kpi']['n']} rows checked")


if __name__ == "__main__":
    main()
