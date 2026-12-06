"""Fit and evaluate a synthetic HR attrition baseline and model."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
NUM = {"Age": (18, 65), "YearsAtCompany": (0, 47), "MonthlyIncome": (1, np.inf),
       "JobSatisfaction": (1, 5), "PerformanceRating": (1, 5)}
CAT = {"Department": {"hr", "it", "sales", "finance", "operations"},
       "OverTime": {"yes", "no"}}
FEATURES = [*NUM, *CAT]
SEED = 42

def load_snapshot(path):
    """Rule-based, row-local normalization only; no fitted statistics."""
    raw = pd.read_csv(path, dtype={"EmployeeID": "string", "Department": "string", "OverTime": "string", "Attrition": "string"})
    d = raw.drop_duplicates().copy()
    if d.EmployeeID.isna().any() or d.EmployeeID.str.strip().eq("").any() or d.EmployeeID.str.strip().duplicated().any():
        raise ValueError("Missing ID or conflicting records after dropping exact duplicate rows.")
    ids = d.EmployeeID.str.strip()
    y = d.Attrition.str.strip().str.lower().map({"yes": 1, "no": 0})
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Expected both classes and a valid target for each employee.")
    X = pd.DataFrame(index=ids)
    for c, (lo, hi) in NUM.items():
        vals = pd.to_numeric(d[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
        X[c] = vals.where(vals.between(lo, hi)).to_numpy()
    for c, allowed in CAT.items():
        vals = d[c].str.strip().str.lower()
        X[c] = vals.where(vals.isin(allowed), "unknown").fillna("unknown").to_numpy()
    return X, pd.Series(y.to_numpy().astype(int), index=ids, name="Attrition"), len(raw), len(raw)-len(d)

def new_pipeline():
    transform = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), list(NUM)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CAT)),
    ])
    return Pipeline([("transform", transform), ("classifier", LogisticRegression(max_iter=1000, random_state=SEED))])

def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "accuracy": accuracy_score(y,pred),
            "balanced_accuracy": balanced_accuracy_score(y,pred),
            "precision": precision_score(y,pred,zero_division=0),
            "recall": recall_score(y,pred,zero_division=0),
            "specificity": float(tn/(tn+fp)), "f1": f1_score(y,pred,zero_division=0),
            "roc_auc": roc_auc_score(y,p), "average_precision": average_precision_score(y,p),
            "brier_loss": brier_score_loss(y,p),
            "confusion": {"TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp)}}

def chart(y, probs, result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    c="#216878"
    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.5), layout="constrained")
    fpr,tpr,_=roc_curve(y,probs)
    ax[0].plot(fpr,tpr,color=c,lw=2,label=f"Logistic AUC {result['roc_auc']:.3f}")
    ax[0].plot([0,1],[0,1],"--",color="#707070",label="Chance")
    ax[0].set(title="A  ROC curve",xlabel="False-positive rate",ylabel="True-positive rate",xlim=(0,1),ylim=(0,1.02))
    ax[0].legend(loc="lower right",fontsize=8,frameon=False)
    precision, recall,_=precision_recall_curve(y,probs)
    ax[1].plot(recall,precision,color=c,lw=2,label=f"Logistic AP {result['average_precision']:.3f}")
    ax[1].axhline(y.mean(),color="#707070",ls="--",label=f"Baseline {y.mean():.3f}")
    ax[1].set(title="B  Precision–recall",xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    ax[1].legend(loc="upper right",fontsize=8,frameon=False)
    cm=result["confusion"]
    mat=np.array([[cm["TN"],cm["FP"]],[cm["FN"],cm["TP"]]])
    ax[2].imshow(mat,cmap="Blues",vmin=0,vmax=mat.max())
    for (row,col),v in np.ndenumerate(mat):
        ax[2].text(col,row,str(v),ha="center",va="center",fontweight="bold",fontsize=12,
                   color="white" if v > mat.max()/2 else "#172b3a")
    ax[2].set(xticks=[0,1],yticks=[0,1],xticklabels=["Stayed","Left"],yticklabels=["Stayed","Left"],
              title=f"C  Confusion at {result['threshold']:.3f}",xlabel="Predicted",ylabel="Actual")
    fig.savefig(out,dpi=120,facecolor="white")
    plt.close(fig)

def run(source, out):
    X,y,nraw,nexact=load_snapshot(source)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=SEED,stratify=y)
    assert Xtr.index.intersection(Xte.index).empty
    model=new_pipeline()
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    cvstats=cross_validate(model,Xtr,ytr,cv=cv,scoring=("roc_auc","average_precision"),error_score="raise")
    oof=cross_val_predict(model,Xtr,ytr,cv=cv,method="predict_proba")[:,1]
    op,orr,ts=precision_recall_curve(ytr,oof)
    valid=np.flatnonzero(orr[:-1]>=.70)
    if not len(valid):
        raise ValueError("Unable to reach the illustrative training recall target.")
    pick=valid[-1]  # Highest threshold reaching 70% recall on training-fold predictions.
    operating_threshold=float(ts[pick])
    base=DummyClassifier(strategy="prior").fit(np.zeros((len(ytr),1)),ytr)
    base_probs=base.predict_proba(np.zeros((len(yte),1)))[:,1]
    pred_probs=model.fit(Xtr,ytr).predict_proba(Xte)[:,1]
    assert np.isfinite(pred_probs).all() and (0<=pred_probs).all() and (pred_probs<=1).all()
    prep=model.named_steps["transform"]
    medians=prep.named_transformers_["num"].named_steps["impute"].statistics_
    assert np.allclose(Xtr[list(NUM)].median().to_numpy(),medians)
    result={"data_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"seed":SEED,
      "raw_rows":nraw,"exact_duplicate_rows_removed":nexact,"unique_employees":len(X),
      "train_rows":len(ytr),"train_positives":int(ytr.sum()),"test_rows":len(yte),"test_positives":int(yte.sum()),
      "numeric_train_medians":dict(zip(NUM,map(float,medians))),"features":FEATURES,
      "train_cross_validation":{"n_folds":5,**{k.removeprefix("test_"):{"mean":float(v.mean()),"sd":float(v.std(ddof=1))}
                    for k,v in cvstats.items() if k.startswith("test_")}},
      "threshold_selection":{"method":"Highest threshold with at least 70% training out-of-fold recall",
      "threshold":operating_threshold,"train_oof_recall":float(orr[pick]),"train_oof_precision":float(op[pick])},
      "dummy_class_prior":metrics(yte,base_probs,.5),"logistic":metrics(yte,pred_probs,.5),
      "logistic_training_threshold":metrics(yte,pred_probs,operating_threshold)}
    assert sum(result["logistic"]["confusion"].values())==len(yte)
    assert result["dummy_class_prior"]["confusion"]["TP"]==0
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    coefficients=pd.DataFrame({"feature":prep.get_feature_names_out(),
      "coefficient":model.named_steps["classifier"].coef_[0]})
    coefficients.to_csv(out/"coefficients.csv",index=False,float_format="%.8f")
    chart(yte,pred_probs,result["logistic_training_threshold"],out/"evaluation_charts.png")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE.parent/"data"/"raw_hr_data.csv")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    print(json.dumps(run(args.data,args.out),indent=2))
