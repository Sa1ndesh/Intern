"""Week 2: reproducible analysis of the Week 1 synthetic HR dataset."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METRICS = ["Age", "MonthlyIncome", "YearsAtCompany", "JobSatisfaction", "PerformanceRating"]

def run(source, out):
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(source, parse_dates=["HireDate"])
    required = {"EmployeeID", "Department", "OverTime", "Attrition", "HireDate", *METRICS}
    if not required.issubset(d.columns) or d[list(required)].isna().any().any():
        raise ValueError("Required columns missing or incomplete.")
    if not d.EmployeeID.is_unique or not set(d.Attrition).issubset({"Yes", "No"}) or not set(d.OverTime).issubset({"Yes","No"}):
        raise ValueError("Duplicate IDs or invalid categorical labels.")
    d = d.assign(Left=d.Attrition.eq("Yes").astype(int), HireYear=d.HireDate.dt.year)
    desc = d[METRICS].describe().T.rename(columns={"50%":"median"})
    def groups(col):
        h = d.groupby(col, observed=True).agg(Employees=("Left","size"), Departures=("Left","sum"),
            MedianIncomeINR=("MonthlyIncome","median"), MedianTenureYears=("YearsAtCompany","median"))
        h["AttritionPct"] = 100 * h.Departures / h.Employees
        return h
    dept = groups("Department").sort_values("AttritionPct", ascending=False)
    overtime = groups("OverTime")
    cohort = groups("HireYear").sort_index()
    ct = pd.crosstab(d.OverTime,d.Attrition).reindex(index=["No","Yes"],columns=["No","Yes"],fill_value=0)
    if (ct.sum(axis=0)==0).any() or (ct.sum(axis=1)==0).any():
        raise ValueError("Both levels are required for the overtime test.")
    chi, chi_p, deg, expected = stats.chi2_contingency(ct, correction=False)
    if expected.min() < 5:
        stat,p = stats.fisher_exact(ct)
        test, effect, label = "Fisher exact", stat, "odds ratio"
    else:
        stat,p = chi,chi_p
        test,effect,label = "Pearson chi-square", np.sqrt(chi/ct.to_numpy().sum()), "Cramer's V"
    rho, rho_p = stats.spearmanr(d.PerformanceRating,d.JobSatisfaction)
    tests = pd.DataFrame([
        {"Question":"Overtime versus attrition","Test":test,"Statistic":stat,"PValueTwoSided":p,"Effect":effect,"EffectType":label},
        {"Question":"Performance rating versus job satisfaction","Test":"Spearman rank","Statistic":rho,"PValueTwoSided":rho_p,"Effect":rho,"EffectType":"Spearman rho"},
    ])
    q1,q3=d.MonthlyIncome.quantile([.25,.75]); lo,hi=q1-1.5*(q3-q1),q3+1.5*(q3-q1)
    flagged=d.loc[~d.MonthlyIncome.between(lo,hi),["EmployeeID","Department","MonthlyIncome"]].copy()
    flagged["Flag"] = np.where(flagged.MonthlyIncome<lo,"Below lower fence","Above upper fence")
    flags=flagged.sort_values("MonthlyIncome")
    meta={"employees":len(d),"departures":int(d.Left.sum()),"attrition_pct":float(100*d.Left.mean()),
          "missing_cells":int(d[list(required)].isna().sum().sum()),"duplicate_ids":int(d.EmployeeID.duplicated().sum()),
          "income_lower_fence":float(lo),"income_upper_fence":float(hi),"income_flags":len(flags),
          "min_overtime_expected":float(expected.min()),"significance_level":.05}
    # Keep the summary file small; analyzed row-level data remains in the original CSV.
    pd.DataFrame([meta]).to_csv(out/"quality_summary.csv",index=False)
    tables={"Descriptive":desc,"Departments":dept,"Overtime":overtime,"Hire Cohorts":cohort,
            "Overtime Counts":ct,"Expected Counts":pd.DataFrame(expected,index=ct.index,columns=ct.columns),
            "Hypothesis Tests":tests,"Income Flags":flags,"Quality":pd.DataFrame([meta])}
    with pd.ExcelWriter(out/"Week_2_Analysis.xlsx",engine="openpyxl") as writer:
        for name,table in tables.items():
            keep_index = name not in {"Hypothesis Tests","Income Flags","Quality"}
            # Keep the precise values in Excel, but display rounded summaries.
            table.to_excel(writer,sheet_name=name,index=keep_index)
            sheet=writer.sheets[name]; sheet.freeze_panes="B2"; sheet.auto_filter.ref=sheet.dimensions
            from openpyxl.styles import Font, PatternFill
            from openpyxl.utils import get_column_letter
            for cell in sheet[1]:
                cell.font=Font(bold=True,color="FFFFFF")
                cell.fill=PatternFill("solid",fgColor="183952")
            for k, cells in enumerate(sheet.columns,1):
                sheet.column_dimensions[get_column_letter(k)].width=max(14,min(49,max(len(str(c.value or "")) for c in cells)+3))
                for c in cells[1:]:
                    if isinstance(c.value,float):
                        c.number_format="0.00E+00" if name=="Hypothesis Tests" and sheet.cell(1,k).value=="PValueTwoSided" else "0.00"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(9.5,3.05),layout="constrained")
    axes[0].hist(d.MonthlyIncome/1000,bins=18,color="#26758a",edgecolor="white")
    axes[0].axvline(d.MonthlyIncome.median()/1000,color="#a2542e",ls="--",label="Median")
    axes[0].legend(frameon=False);axes[0].set(title="A  Monthly income",xlabel="INR thousands",ylabel="Employees")
    a=dept.sort_values("AttritionPct")
    axes[1].barh(a.index,a.AttritionPct,color="#26758a")
    axes[1].axvline(meta["attrition_pct"],color="#a2542e",ls="--")
    axes[1].set(title="B  Department attrition",xlabel="Departures per 100 employees")
    data=[d.loc[d.OverTime==label,"YearsAtCompany"] for label in ["No","Yes"]]
    axes[2].boxplot(data,showfliers=True,patch_artist=True,boxprops={"facecolor":"#bdd8df"})
    axes[2].set_xticks([1,2],["No","Yes"])
    axes[2].set(title="C  Tenure by overtime",xlabel="Overtime recorded",ylabel="Years at company")
    fig.savefig(out/"statistical_charts.png",dpi=135,facecolor="white")
    plt.close(fig)
    # Include full-precision output for independent review, reconstruction, and report automation.
    def records(t):
        return json.loads(t.reset_index().to_json(orient="records",double_precision=12))
    result={"overview":meta,"descriptive":records(desc),"departments":records(dept),
            "overtime":records(overtime),"hire_cohorts":records(cohort),"tests":json.loads(tests.to_json(orient="records",double_precision=12))}
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    assert dept.Employees.sum()==len(d) and cohort.Departures.sum()==d.Left.sum()
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE.parent/"data"/"cleaned_hr_data.csv")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    print(json.dumps(run(args.data,args.out)["overview"],indent=2))
