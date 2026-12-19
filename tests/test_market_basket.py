import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from market_basket import *

class TestMarketBasket(unittest.TestCase):
    def test_ordinal_maps(self):
        ranks=pd.Series(list(FREQUENCY_ORDER)).map(FREQUENCY_ORDER).tolist()
        self.assertEqual(ranks,[0,1,2,3,4])
        x=parse_rating(pd.Series(["Not at all helpful","Somewhat helpful","Extremely helpful","unknown","5","9"]),"Recommendation_Helpfulness")
        self.assertEqual(x.iloc[0],1);self.assertEqual(x.iloc[1],3);self.assertEqual(x.iloc[2],5);self.assertTrue(pd.isna(x.iloc[3]));self.assertEqual(x.iloc[4],5);self.assertTrue(pd.isna(x.iloc[5]))
    def test_basket_rules(self):
        values=pd.Series(["A;B;a","A;B","A;C","C",None]).map(parse_categories)
        matrix=category_matrix(values)
        self.assertEqual(len(matrix),4)
        self.assertEqual(int(matrix.A.sum()),3)
        rules=association_rules(matrix,min_support=0,min_confidence=0)
        ab=rules[rules.Antecedent.eq("A")&rules.Consequent.eq("B")].iloc[0]
        self.assertAlmostEqual(ab.Support,.5)
        self.assertAlmostEqual(ab.Confidence,2/3)
        self.assertAlmostEqual(ab.Lift,4/3)
    def test_demo_and_segments(self):
        raw,_=load_survey(ROOT);df,audit=clean_survey(raw)
        self.assertEqual(len(raw),800);self.assertEqual(len(df),799)
        self.assertEqual(audit["duplicate_headers_retained"],1)
        self.assertEqual(audit["exact_duplicates_removed"],1)
        self.assertEqual(audit["empty_category_selection"],1)
        self.assertEqual(audit["missing_or_unrecognized_Recommendation_Helpfulness"],1)
        self.assertEqual(audit["conflicting_rows_Personalized_Recommendation_Frequency__duplicate2"],1)
        self.assertTrue(df.age.ge(18).all())
        segments=rule_segments(df)
        frequent=segments.eq("Frequent Buyers")
        self.assertTrue(df.loc[frequent,"FrequencyRank"].ge(3).all())
        self.assertTrue(df.loc[frequent,"Shopping_Satisfaction"].ge(4).all())
        assignment,profile,score=cluster_profiles(df)
        self.assertEqual(len(profile),3);self.assertEqual(int(profile.Respondents.sum()),len(df))
        self.assertTrue(np.isfinite(score))

if __name__=="__main__":unittest.main()
