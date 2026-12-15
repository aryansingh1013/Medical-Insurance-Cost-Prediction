import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_validate
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from preprocessing import build

root = Path(__file__).resolve().parent
out, saved = root/'outputs', root/'models'
for folder in (out,saved):
    folder.mkdir(exist_ok=True)
data = pd.read_csv(root/'data/insurance.csv').drop_duplicates()
x, test, y, actual = train_test_split(data.drop(columns='charges'),data.charges,
                                      test_size=.2,random_state=42)
folds = KFold(5,shuffle=True,random_state=42)
models = {
    'Mean':(DummyRegressor(),dict(strategy=['mean','median'])),
    'Linear':(LinearRegression(),dict(fit_intercept=[True,False])),
    'SVR':(SVR(C=10000),dict(C=[5000,10000,30000],gamma=['scale',.03],epsilon=[.1,100])),
    'Forest':(RandomForestRegressor(random_state=42),dict(n_estimators=[100,150],max_depth=[5,None],min_samples_leaf=[1,5])),
    'Boosting':(GradientBoostingRegressor(random_state=42),dict(n_estimators=[60,100],learning_rate=[.05,.1],max_depth=[2,3],subsample=[1.,.85]))}
scores = dict(MAE='neg_mean_absolute_error',MSE='neg_mean_squared_error',
              RMSE='neg_root_mean_squared_error',R2='r2',MAPE='neg_mean_absolute_percentage_error')
assert y.min()>1 and actual.min()>1
rows = []
def compare(name, extra, pipeline):
    results = cross_validate(pipeline,x,y,cv=folds,scoring=scores,error_score='raise')
    rows.append(dict(Model=name,Engineered=extra,**{
        k:results['test_'+k].mean()*({'R2':1,'MAPE':-100}.get(k,-1)) for k in scores}))

for name,(model,grid) in models.items():
    for extra in (False,True):
        compare(name,extra,build(model,extra))
winner = min(rows,key=lambda r:r['RMSE'])
name, extra = winner['Model'], winner['Engineered']
model, grid = models[name]
pipe = build(model,extra)
prefix = pipe.steps[-1][0]+'__'
search = GridSearchCV(pipe,{prefix+k:v for k,v in grid.items()},cv=folds,
                      scoring=scores['RMSE']).fit(x,y)
best = search.best_estimator_
compare(name+' tuned',extra,best)
pd.DataFrame(rows).to_csv(out/'model_comparison.csv',index=False)
pred = best.predict(test)
err = actual-pred
pct = 100*err.abs()/actual
test.assign(actual_charges=actual,predicted_charges=pred,residual=err,
            absolute_error=err.abs(),percentage_error=pct).to_csv(out/'prediction_results.csv',index=False)
imp = permutation_importance(best,test,actual,scoring=scores['RMSE'],random_state=42,n_repeats=10)
pd.DataFrame(dict(feature=x.columns,increase=imp.importances_mean,std=imp.importances_std)).sort_values(
    'increase',ascending=False).to_csv(out/'feature_importance.csv',index=False)
meta = dict(model=name,engineered=extra,params=search.best_params_,before=winner['RMSE'],
            after=-search.best_score_,train_rmse=np.mean((best.predict(x)-y)**2)**.5,
            test=dict(MAE=err.abs().mean(),MSE=(err**2).mean(),RMSE=(err**2).mean()**.5,
                      R2=r2_score(actual,pred),MAPE=pct.mean()),
            bounds=x.describe().loc[['min','max']].to_dict())
print(meta)
(saved/'model_metadata.json').write_text(json.dumps(meta,indent=2))
joblib.dump(best,saved/'best_model.joblib',compress=3)

