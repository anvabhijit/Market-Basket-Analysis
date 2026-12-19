"""Create a fully synthetic adult shopping survey with the coursework's column layout."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(42)
categories=["Groceries and Gourmet Food","Beauty and Personal Care","Clothing and Fashion","Home and Kitchen","others"]
frequencies=["Less than once a month","Once a month","Few times a month","Once a week","Multiple times a week"]
helpfulness=["Not at all helpful","Slightly helpful","Somewhat helpful","Very helpful","Extremely helpful"]
reliability=["Not at all reliable","Slightly reliable","Somewhat reliable","Very reliable","Extremely reliable"]
rows=[]
for i in range(799):
    rank=int(rng.choice(5,p=[.17,.18,.24,.24,.17]))
    rec=str(rng.choice(["No","Sometimes","Yes"],p=[.28,.37,.35]))
    h=int(np.clip(np.rint(rng.normal({"No":2.6,"Sometimes":3.3,"Yes":3.8}[rec],1)),1,5))
    r=int(rng.integers(1,6))
    rating=int(np.clip(np.rint(rng.normal(2.7+.23*(r-3),1.05)),1,5))
    sat=int(np.clip(np.rint(rng.normal(3+.23*(h-3)+.18*(rank-2),1.1)),1,5))
    # Synthetic latent basket types introduce demonstration-only co-selection patterns.
    kind=int(rng.choice(3,p=[.38,.34,.28]))
    probs=([.75,.35,.27,.65,.16],[.29,.78,.76,.28,.16],[.41,.36,.45,.39,.50])[kind]
    basket=[c for c,p in zip(categories,probs) if rng.random()<p]
    if not basket:basket=[str(rng.choice(categories))]
    purchase=";".join(basket)
    if i==12: purchase=""
    if i==24: purchase+=";"+basket[0].lower()
    timestamp=(pd.Timestamp("2023-06-06 09:00:00")+pd.Timedelta(minutes=i*7)).strftime("%Y/%m/%d %I:%M:%S %p")+" GMT+5:30"
    rows.append([timestamp,int(rng.integers(18,68)),str(rng.choice(["Male","Female","Others","Prefer not to say"])),
        frequencies[rank],purchase,rec,str(rng.choice(frequencies)),
        "" if i==41 else str(rng.choice(["Keyword","categories","Filter","others"])),
        str(rng.choice(["First page","Several pages","All results"])),int(rng.integers(1,6)),
        str(rng.choice(["Yes","No","Sometimes"])),str(rng.choice(["Always","Often","Sometimes","Rarely"])),
        str(rng.choice(["Found a better price elsewhere","High shipping costs","Changed my mind or no longer need the item","others"])),
        str(rng.choice(["Often","Sometimes","Rarely","Never"])),str(rng.choice(["Yes","No","Sometimes"])),
        reliability[r-1],helpfulness[int(rng.integers(0,5))],
        ("No" if rec!="No" else "Yes") if i==3 else rec,
        "Unrecognized response" if i==8 else helpfulness[h-1],rating,sat,
        str(rng.choice(["Convenience","Variety","Discounts","Delivery"])),
        str(rng.choice(["Shipping","Search","Pricing","Recommendations"])),int(rng.integers(1,15))])
rows.append(rows[2].copy())
columns=["Timestamp","age","Gender","Purchase_Frequency","Purchase_Categories","Personalized_Recommendation_Frequency",
    "Browsing_Frequency","Product_Search_Method","Search_Result_Exploration","Customer_Reviews_Importance","Add_to_Cart_Browsing",
    "Cart_Completion_Frequency","Cart_Abandonment_Factors","Saveforlater_Frequency","Review_Left","Review_Reliability",
    "Review_Helpfulness","Personalized_Recommendation_Frequency","Recommendation_Helpfulness","Rating_Accuracy ",
    "Shopping_Satisfaction","Service_Appreciation","Improvement_Areas","transaction"]
path=ROOT/"data"/"demo_survey.csv"
pd.DataFrame(rows,columns=columns).to_csv(path,index=False)
print(f"Generated {len(rows)} synthetic adult responses at {path.relative_to(ROOT)}")
