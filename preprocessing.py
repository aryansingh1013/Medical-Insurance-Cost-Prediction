import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def engineer(x):
    return x.assign(
        age_group=pd.cut(x.age,[17,25,35,45,55,float('inf')],labels=['18–25','26–35','36–45','46–55','56+']),
        bmi_group=pd.cut(x.bmi,[0,18.5,25,30,float('inf')],right=False,
                         labels=['Underweight','Normal','Overweight','Obese']),
        interaction=x.bmi*x.smoker.map({'yes':1,'no':0}))

def build(model, extra):
    nums = ['age','bmi','children'] + (['interaction'] if extra else [])
    cats = ['sex','region','smoker'] + (['age_group','bmi_group'] if extra else [])
    transform = ColumnTransformer([
        ('numbers',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums),
        ('groups',make_pipeline(SimpleImputer(strategy='most_frequent'),
                                OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cats)])
    return make_pipeline(FunctionTransformer(engineer if extra else None),transform,model)

