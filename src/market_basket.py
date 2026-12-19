"""Shared survey preparation, behavioral segmentation, and category co-selection."""
from pathlib import Path
from itertools import permutations
import os
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

REQUIRED = [
    "Timestamp","age","Gender","Purchase_Frequency","Purchase_Categories",
    "Personalized_Recommendation_Frequency","Browsing_Frequency","Product_Search_Method",
    "Search_Result_Exploration","Customer_Reviews_Importance","Add_to_Cart_Browsing",
    "Cart_Completion_Frequency","Cart_Abandonment_Factors","Saveforlater_Frequency",
    "Review_Left","Review_Reliability","Review_Helpfulness","Recommendation_Helpfulness",
    "Rating_Accuracy","Shopping_Satisfaction","Service_Appreciation","Improvement_Areas","transaction",
]
FREQUENCY_ORDER = {
    "less than once a month":0, "once a month":1, "few times a month":2,
    "once a week":3, "multiple times a week":4,
}
RATING_COLUMNS = ["Customer_Reviews_Importance","Shopping_Satisfaction",
                  "Recommendation_Helpfulness","Review_Reliability","Review_Helpfulness","Rating_Accuracy"]
HELPFULNESS = {"not at all helpful":1, "slightly helpful":2, "somewhat helpful":3,
               "very helpful":4, "extremely helpful":5, "not helpful":1, "neutral":3}
RELIABILITY = {"not at all reliable":1, "slightly reliable":2, "somewhat reliable":3,
               "very reliable":4,"extremely reliable":5,"not reliable":1,"neutral":3}
CATEGORY_MAP = {"groceries and gourmet food":"Groceries and Gourmet Food",
                "beauty and personal care":"Beauty and Personal Care",
                "clothing and fashion":"Clothing and Fashion","home and kitchen":"Home and Kitchen",
                "others":"Other","other":"Other"}

def load_survey(root):
    override=os.environ.get("MARKET_BASKET_DATA_PATH")
    path=Path(override).expanduser().resolve() if override else Path(root)/"data"/"demo_survey.csv"
    if not path.is_file(): raise FileNotFoundError(path)
    data=pd.read_csv(path,dtype="string")
    return data, "USER-SUPPLIED PRIVATE DATA" if override else "SYNTHETIC ADULT SURVEY — demonstration only"

def tidy_text(s):
    return s.astype("string").str.strip().str.replace(r"\s+"," ",regex=True).replace("",pd.NA)

def normalize_headers(raw):
    """Retain repeated survey questions as alternate columns; first occurrence is primary."""
    df=raw.copy()
    trimmed=[str(x).strip() for x in df.columns]
    cased={c.casefold():c for c in REQUIRED}
    lower_set={x.casefold() for x in trimmed}
    seen={}; new=[]; repeated=[]
    for name in trimmed:
        stem=re.sub(r"\.\d+$","",name)
        if stem!=name and stem.casefold() in lower_set: name=stem
        name=cased.get(name.casefold(),name)
        seen[name]=seen.get(name,0)+1
        if seen[name]>1:
            alt=f"{name}__duplicate{seen[name]}"
            new.append(alt);repeated.append((name,alt))
        else: new.append(name)
    df.columns=new
    missing=sorted(set(REQUIRED)-set(df.columns))
    if missing: raise ValueError(f"Missing required survey columns: {missing}")
    return df,repeated

def parse_rating(values,col):
    """Map numeric 1–5 or explicitly recognized ordinal response labels; leave all else missing."""
    x=tidy_text(values).str.casefold()
    n=pd.to_numeric(x,errors="coerce")
    mapping=HELPFULNESS if col in ["Recommendation_Helpfulness","Review_Helpfulness"] else RELIABILITY if col=="Review_Reliability" else {}
    if mapping: n=n.fillna(x.map(mapping))
    return n.where(n.between(1,5)&n.eq(n.round())).astype("Float64")

def parse_categories(value):
    """Split a semicolon-delimited multi-select response; deduplicate within a respondent."""
    if pd.isna(value): return tuple()
    result=set()
    for token in str(value).split(";"):
        clean=" ".join(token.strip().split()).casefold()
        if clean in {"","unknown","n/a","na","none","nan","<na>"}: continue
        result.add(CATEGORY_MAP.get(clean,clean.title()))
    return tuple(sorted(result))

def clean_survey(raw):
    df,dup=normalize_headers(raw)
    before=len(df);df=df.drop_duplicates().copy()
    audit={"raw_rows":before,"exact_duplicates_removed":before-len(df),"duplicate_headers_retained":len(dup)}
    for primary,alt in dup:
        a,b=tidy_text(df[primary]).str.casefold(),tidy_text(df[alt]).str.casefold()
        audit[f"conflicting_rows_{alt}"]=int((a.notna()&b.notna()&a.ne(b)).sum())
    for col in df.select_dtypes(include=["string","object"]).columns:
        df[col]=tidy_text(df[col])
    for col in RATING_COLUMNS:
        df[col]=parse_rating(df[col],col)
        audit[f"missing_or_unrecognized_{col}"]=int(df[col].isna().sum())
    age=pd.to_numeric(df["age"],errors="coerce")
    df["age"]=age.where(age.between(0,120)).astype("Float64")
    audit["missing_or_invalid_age"]=int(df.age.isna().sum())
    df["Gender"]=df["Gender"].str.title().fillna("Unknown")
    for col in ["Purchase_Frequency","Product_Search_Method","Personalized_Recommendation_Frequency",
                "Browsing_Frequency","Cart_Abandonment_Factors","Cart_Completion_Frequency"]:
        df[col]=df[col].str.casefold().fillna("unknown")
    df["FrequencyRank"]=df.Purchase_Frequency.map(FREQUENCY_ORDER).astype("Float64")
    df["Categories"]=df.Purchase_Categories.map(parse_categories)
    audit["unrecognized_frequency"]=int(df.FrequencyRank.isna().sum())
    audit["empty_category_selection"]=int(df.Categories.map(len).eq(0).sum())
    audit["clean_rows"]=len(df)
    return df.reset_index(drop=True),pd.Series(audit,name="Count")

def rule_segments(df):
    r=df.FrequencyRank;s=df.Shopping_Satisfaction
    result=pd.Series("Unclassified",index=df.index,dtype="string")
    valid=r.notna()&s.notna()
    result.loc[valid]="Occasional Shoppers"
    result.loc[valid&s.le(2)]="At-Risk Customers"
    result.loc[valid&r.ge(3)&s.ge(4)]="Frequent Buyers"
    return result

def cluster_profiles(df,n_clusters=3):
    features=df[["FrequencyRank","Shopping_Satisfaction"]].dropna().astype(float)
    if len(features)<=n_clusters or len(features.drop_duplicates())<n_clusters:
        raise ValueError("Insufficient distinct eligible responses for the requested clusters.")
    x=StandardScaler().fit_transform(features)
    with threadpool_limits(limits=1):
        labels=KMeans(n_clusters=n_clusters,random_state=42,n_init=20).fit_predict(x)
        score=silhouette_score(x,labels) if 1<len(set(labels))<len(features) else float("nan")
    assignment=pd.Series(pd.NA,index=df.index,dtype="Int64")
    assignment.loc[features.index]=labels
    details=features.assign(Cluster=labels).groupby("Cluster").agg(
        Respondents=("FrequencyRank","size"),
        MeanFrequencyRank=("FrequencyRank","mean"),
        MeanSatisfaction=("Shopping_Satisfaction","mean"),
    )
    return assignment,details,float(score)

def category_matrix(categorized):
    """One binary row per nonempty survey response (not per customer order)."""
    valid=categorized[categorized.map(len).gt(0)]
    names=sorted({item for row in valid for item in row})
    return pd.DataFrame([{item:item in row for item in names} for row in valid],
                        index=valid.index,columns=names,dtype=bool)

def category_popularity(matrix):
    if matrix.empty: return pd.DataFrame(columns=["Respondents","Support"])
    counts=matrix.sum().sort_values(ascending=False)
    return pd.DataFrame({"Respondents":counts,"Support":counts/len(matrix)})

def association_rules(matrix,min_support=.03,min_confidence=.25):
    """Exact directional pairwise rules for category co-selections."""
    if not 0<=min_support<=1 or not 0<=min_confidence<=1:
        raise ValueError("Thresholds must be in [0,1].")
    columns=["Antecedent","Consequent","CoSelections","Support","Confidence","Lift"]
    if matrix.empty: return pd.DataFrame(columns=columns)
    n=len(matrix);freq=matrix.sum(); rows=[]
    for a,b in permutations(matrix.columns,2):
        if not freq[a] or not freq[b]: continue
        shared=int((matrix[a]&matrix[b]).sum())
        support=shared/n;confidence=shared/freq[a]
        if shared and support>=min_support and confidence>=min_confidence:
            rows.append((a,b,shared,support,confidence,confidence/(freq[b]/n)))
    return pd.DataFrame(rows,columns=columns).sort_values(["Lift","Support","Confidence"],ascending=False).reset_index(drop=True)

def ordinal_relationship(df,a,b):
    pair=df[[a,b]].dropna().astype(float)
    value=pair[a].corr(pair[b],method="spearman") if len(pair)>=3 and pair[a].nunique()>1 and pair[b].nunique()>1 else np.nan
    return {"Pair":f"{a} vs {b}","ValidPairs":len(pair),"SpearmanRho":value}
