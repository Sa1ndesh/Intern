"""Generate, clean and validate synthetic HR data. Run from any directory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'week_1'

def generate():
    rng = np.random.default_rng(42)
    n = 1000
    age = rng.integers(21, 61, n)
    tenure = np.minimum(rng.integers(0, 21, n), age-18)
    overtime = rng.choice(['Yes','No'], n, p=[.3,.7])
    satisfaction = rng.integers(1,6,n)
    probability = 1/(1+np.exp(-(-2.0 + .9*(overtime=='Yes') + .45*(3-satisfaction) - .04*tenure)))
    df = pd.DataFrame({'EmployeeID':[f'E{i:04d}' for i in range(1,n+1)], 'Age':age,
        'Department':rng.choice(['HR','IT','Sales','Finance','Operations'],n),
        'MonthlyIncome':np.round(25000+tenure*3500+rng.uniform(0,45000,n),2),
        'YearsAtCompany':tenure,'JobSatisfaction':satisfaction,
        'PerformanceRating':rng.integers(1,6,n),'OverTime':overtime,
        'Attrition':np.where(rng.random(n)<probability,'Yes','No'),
        'HireDate':(pd.Timestamp('2026-01-01')-pd.to_timedelta(tenure*365+rng.integers(0,365,n),unit='D')).strftime('%Y-%m-%d')})
    # Inject disjoint, known quality defects for reproducible practice.
    df.loc[0:19,'MonthlyIncome']=np.nan
    df.loc[20:29,'Department']=None
    df.loc[30:39,'Age']=-5
    df.loc[40:49,'PerformanceRating']=9
    df.loc[50:69,'Department']=df.loc[50:69,'Department'].str.lower().str.pad(12)
    df.loc[70:79,'OverTime']=df.loc[70:79,'OverTime'].str.lower()+' '
    df['MonthlyIncome']=df['MonthlyIncome'].astype(object)
    df.loc[80:89,'MonthlyIncome']=df.loc[80:89,'MonthlyIncome'].map(lambda x:f'{x:,.2f}')
    df.loc[90:99,'HireDate']=pd.to_datetime(df.loc[90:99,'HireDate']).dt.strftime('%d/%m/%Y')
    return pd.concat([df,df.iloc[100:115]],ignore_index=True)

def clean(raw):
    audit={ 'raw_rows':len(raw),'raw_missing':int(raw.isna().sum().sum()),'duplicates_removed':int(raw.duplicated().sum())}
    df=raw.drop_duplicates().copy()
    # Normalize categories without inventing unknown departments.
    mapping={'hr':'HR','it':'IT','sales':'Sales','finance':'Finance','operations':'Operations'}
    df['Department']=df.Department.str.strip().str.lower().map(mapping).fillna('Unknown')
    df['OverTime']=df.OverTime.str.strip().str.title()
    df['Attrition']=df.Attrition.str.strip().str.title()
    df['MonthlyIncome']=pd.to_numeric(df.MonthlyIncome.astype(str).str.replace(',','',regex=False),errors='coerce')
    for col,lo,hi in [('Age',18,65),('PerformanceRating',1,5),('JobSatisfaction',1,5),('YearsAtCompany',0,47),('MonthlyIncome',1,float('inf'))]:
        df[col]=pd.to_numeric(df[col],errors='coerce')
        invalid=df[col].notna() & ~df[col].between(lo,hi)
        audit[col+'_invalid']=int(invalid.sum())
        df.loc[invalid,col]=np.nan
        audit[col+'_imputed']=int(df[col].isna().sum())
        median=df[col].median()
        df[col]=df[col].fillna(median if col=='MonthlyIncome' else round(median))
        if col!='MonthlyIncome': df[col]=df[col].astype(int)
    # Explicit date formats avoid ambiguous day/month parsing.
    dates=pd.to_datetime(df.HireDate,format='%Y-%m-%d',errors='coerce')
    dates=dates.fillna(pd.to_datetime(df.HireDate,format='%d/%m/%Y',errors='coerce'))
    df['HireDate']=dates.dt.strftime('%Y-%m-%d')
    # Fail loudly on unresolved defects rather than silently discarding records.
    assert df.EmployeeID.is_unique and not df.isna().any().any()
    assert not df.duplicated().any()
    assert df.Department.isin([*mapping.values(),'Unknown']).all()
    assert df.OverTime.isin(['Yes','No']).all() and df.Attrition.isin(['Yes','No']).all()
    assert (df.YearsAtCompany<=df.Age-18).all()
    assert (dates<=pd.Timestamp('2026-01-01')).all()
    audit.update(clean_rows=len(df),clean_missing=int(df.isna().sum().sum()),unknown_department=int((df.Department=='Unknown').sum()),clean_duplicates=int(df.duplicated().sum()))
    return df,audit

def main():
    DATA.mkdir(exist_ok=True)
    generate().to_csv(DATA/'raw_hr_data.csv',index=False)
    raw=pd.read_csv(DATA/'raw_hr_data.csv')
    df,audit=clean(raw)
    df.to_csv(DATA/'cleaned_hr_data.csv',index=False)
    df.describe(include='all').to_csv(OUT/'summary_statistics.csv')
    df.groupby('Department').agg(employees=('EmployeeID','size'),mean_income=('MonthlyIncome','mean'),attrition_rate=('Attrition',lambda x:(x=='Yes').mean())).to_csv(OUT/'department_summary.csv')
    (OUT/'cleaning_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
    return df,audit
if __name__=='__main__': main()
