import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="InsurePredict",layout="wide")
root = Path(__file__).resolve().parent
px.defaults.color_discrete_sequence = ["#107B79","#E97950","#3859A6","#A880BF"]

@st.cache_data
def read(path):
    return pd.read_csv(root/path)

@st.cache_resource
def load():
    return joblib.load(root/"models/best_model.joblib")

def cards(values):
    for col,(label,value) in zip(st.columns(len(values)),values.items()):
        col.metric(label,value,border=True)

def chart(fig):
    fig.update_layout(height=360,margin=dict(t=55,b=25,l=15,r=15))
    st.plotly_chart(fig,use_container_width=True)

d = read("data/insurance.csv").drop_duplicates()
m = json.loads((root/"models/model_metadata.json").read_text())
t = m["test"]
st.sidebar.title("InsurePredict")
page = st.sidebar.radio("Medical Insurance Cost Analytics",["Overview","Predict","Analytics","Performance"])
st.sidebar.caption("Project 18  /  Regression")
st.title({"Overview":"Medical insurance costs","Predict":"Estimate annual charges",
          "Analytics":"Explore the data","Performance":"Model performance"}[page])
st.caption("Educational estimates only. Annual USD is assumed. These figures are neither official quotes nor eligibility advice.")
labels = dict(age="Age (years)",charges="Charges (USD)",bmi="BMI (kg/m²)",smoker="Smoker",children="Dependents",region="Region")
options = lambda key: sorted(d[key].unique())

if page=="Overview":
    st.write("Explore how age, BMI and smoking relate to billed charges, or choose **Predict** to estimate costs for a profile.")
    cards({"Unique records":f"{len(d):,}","Mean charges":f"${d.charges.mean():,.0f}",
           "Mean BMI":f"{d.bmi.mean():.1f}","Smokers":f"{d.smoker.eq('yes').mean():.1%}"})
    chart(px.scatter(d,x="age",y="charges",color="smoker",opacity=.65,labels=labels,title="Charges by age and smoking status"))
    cards({"Selected model":m["model"],"Test RMSE":f"${t['RMSE']:,.0f}","Test R²":round(t["R2"],3)})
    st.caption("Medical Cost Personal Dataset • 1,338 rows before removing one exact repeat.")
    st.link_button("View the executed analysis notebook",
                   "https://github.com/aryansingh1013/Medical-Insurance-Cost-Prediction/blob/main/notebooks/insurance_analysis.ipynb")
elif page=="Predict":
    with st.form("estimate"):
        a,b = st.columns(2)
        age = a.slider("Age (years)",18,100,35)
        bmi = a.number_input("BMI (kg/m²)",0.,100.,26.,.1)
        children = a.number_input("Dependents",0,20,1)
        sex = b.radio("Gender as recorded",options("sex"),horizontal=True)
        smoker = b.radio("Smoker",options("smoker"),horizontal=True)
        region = b.selectbox("Region",options("region"))
        submit = st.form_submit_button("Predict Insurance Cost",type="primary")
    if submit:
        if not bmi>0:
            st.error("Enter a positive BMI.")
            st.stop()
        row = dict(age=age,sex=sex,bmi=bmi,children=children,smoker=smoker,region=region)
        for key,r in m["bounds"].items():
            if not r["min"]<=row[key]<=r["max"]:
                st.warning(f"{key.title()} outside training range {r['min']}–{r['max']}. Estimate may be unreliable.")
        value = load().predict(pd.DataFrame([row]))[0]
        if value<=0:
            st.error("Model returned an implausible amount. Check the inputs.")
            st.stop()
        group = d[d.smoker==smoker].charges
        cards({"Annual estimate":f"${value:,.2f}","Monthly equivalent":f"${value/12:,.2f}",
               "Same smoking status · median":f"${group.median():,.0f}"})
        st.caption(f"Comparison uses {len(group)} records. Monthly amount is annual divided by 12.")
elif page=="Analytics":
    a,b = st.columns(2)
    lo,hi = a.slider("Age range",18,64,(18,64))
    low,high = b.slider("BMI range",15.,54.,(15.,54.))
    f = d[d.age.between(lo,hi)&d.bmi.between(low,high)]
    for col,k in zip(st.columns(3),["smoker","sex","region"]):
        choice = col.multiselect(k.title(),options(k),options(k))
        f = f[f[k].isin(choice)]
    if f.empty:
        st.info("Expand your filters to include records.")
        st.stop()
    st.write(f"{len(f)} records · Mean USD {f.charges.mean():,.0f} · Median USD {f.charges.median():,.0f}")
    with st.expander("Outliers in the selected records"):
        numeric = f.select_dtypes("number")
        q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
        margin = 1.5 * (q3 - q1)
        outside = numeric.lt(q1 - margin) | numeric.gt(q3 + margin)
        st.dataframe(pd.DataFrame({"Lower fence": q1 - margin, "Upper fence": q3 + margin,
                                   "Flagged": outside.sum()}).round(2))
        st.caption("Fences extend 1.5 interquartile ranges beyond each quartile. All observations remain in the analysis.")
    for k in ["charges","age","bmi"]:
        chart(px.histogram(f,x=k,labels=labels,title=labels[k]+" distribution").update_yaxes(title="Records"))
    for k in ["smoker","children","bmi","age"]:
        chart(px.box(f,x=k,y="charges",labels=labels,title="Charges by "+labels[k]))
        if k in ["age","bmi"]:
            chart(px.scatter(f,x=k,y="charges",color="smoker",labels=labels,title=labels[k]+" and charges"))
        else:
            st.write("Mean charges by group (USD) · "+" · ".join(f"{g} → {v:,.0f}" for g,v in f.groupby(k).charges.mean().items()))
    chart(px.imshow(f.corr(numeric_only=True),text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu",title="Pearson correlations"))
    reg = f.groupby("region",as_index=False).charges.mean().sort_values("charges")
    chart(px.bar(reg,x="region",y="charges",labels=labels,title="Mean charges by region"))
    st.caption(f"Regional means span ${reg.charges.max()-reg.charges.min():,.0f}. Differences may reflect the mix of people in each region.")
else:
    c,i,p = [read("outputs/"+k+".csv") for k in ["model_comparison","feature_importance","prediction_results"]]
    st.subheader("Held-out results")
    cards({k:f"{v:,.3f}" for k,v in t.items()})
    st.write(f"{m['model']} had the lowest initial five-fold RMSE. Grid search moved it from {m['before']:,.0f} to {m['after']:,.0f}. Training RMSE was {m['train_rmse']:,.0f}.")
    st.caption("MAPE is a percentage. MSE is in squared dollars. Similar training and validation RMSE suggest limited overfitting.")
    st.subheader("Five-fold training comparison")
    st.caption("Extended inputs add age group, BMI category and BMI × smoking indicator.")
    with st.expander("Selected parameters and error distribution"):
        st.json(m["params"])
        st.write(f"Median absolute error was USD {p.absolute_error.median():,.0f}. "
                 f"The largest miss was USD {p.absolute_error.max():,.0f}. "
                 "A few large errors raise RMSE because it squares each miss.")
    st.dataframe(c.round(3),hide_index=True)
    c["Features"] = c.Engineered.map({True:"Extended",False:"Original"})
    for k in ["RMSE","R2"]:
        chart(px.bar(c,x="Model",y=k,color="Features",barmode="group",title=k+" by model"))
    fig = px.scatter(p,x="actual_charges",y="predicted_charges",title="Test predictions · diagonal indicates perfect agreement")
    v = p.actual_charges.max()
    fig.add_shape(type="line",x0=0,y0=0,x1=v,y1=v)
    chart(fig)
    chart(px.histogram(p,x="residual",title="Residuals · actual minus predicted (USD)"))
    chart(px.bar(i,x="increase",y="feature",error_x="std",orientation="h",title="Increase in RMSE after shuffling each input",labels={"increase":"RMSE increase (USD)"}))
    st.write("Larger increases indicate more reliance on that input, including derived features. Associations cannot establish cause. Demographic patterns can reproduce sampling bias.")
    for filename in ["prediction_results.csv","model_comparison.csv","feature_importance.csv"]:
        st.download_button("Download "+filename,(root/"outputs"/filename).read_bytes(),filename,"text/csv")

