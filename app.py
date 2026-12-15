import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="InsurePredict",layout="wide",page_icon=":material/monitor_heart:")
root = Path(__file__).resolve().parent
st.html("<style>" + (root/"style.css").read_text(encoding="utf8") + "</style>")
px.defaults.category_orders = {"smoker":["no","yes"]}
px.defaults.color_discrete_sequence = ["#107B79","#E97950","#3859A6","#A880BF"]

@st.cache_data
def read(path):
    return pd.read_csv(root/path)

@st.cache_resource
def load():
    return joblib.load(root/"models/best_model.joblib")

def cards(values):
    with st.container(key="metrics_"+next(iter(values)).split()[0]):
        for col,(label,value) in zip(st.columns(len(values)),values.items()):
            col.metric(label,value)

def chart(fig):
    fig.update_layout(height=365,margin=dict(t=55,b=12,l=10,r=12),
                      title_font=dict(size=16,color="#15324b"),
                      legend=dict(orientation="h",y=-.24))
    fig.update_yaxes(gridcolor="#e6edf2")
    fig.update_xaxes(gridcolor="#edf2f6")
    st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False,"scrollZoom":False})

d = read("data/insurance.csv").drop_duplicates()
m = json.loads((root/"models/model_metadata.json").read_text())
t = m["test"]
def go(target):
    st.session_state.page = target

def reset_filters():
    for key in ["years","mass","smoker","sex","region"]:
        st.session_state.pop(key,None)

st.sidebar.markdown("## :material/monitor_heart: InsurePredict")
st.sidebar.caption("MEDICAL COST ANALYTICS")
page = st.sidebar.radio("Medical Insurance Cost Analytics",["Overview","Predict","Analytics","Performance"],
                        key="page",label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.write("**Medical Cost Personal Dataset**")
st.sidebar.caption(f"{len(d):,} unique profiles · 4 US regions")
st.sidebar.caption("Project 18  /  Regression")
st.html(f'<div class="eyebrow">INSUREPREDICT &nbsp; / &nbsp; {page.upper()}</div>')
st.title({"Overview":"Medical insurance costs","Predict":"Estimate annual charges",
          "Analytics":"Explore the data","Performance":"Model performance"}[page])
st.caption("Educational estimates only. Annual USD is assumed. These figures are neither official quotes nor eligibility advice.")
labels = dict(age="Age (years)",charges="Charges (USD)",bmi="BMI (kg/m²)",smoker="Smoker",children="Dependents",region="Region")
options = lambda key: sorted(d[key].unique())

if page=="Overview":
    st.button("Estimate my costs",icon=":material/calculate:",type="primary",on_click=go,args=("Predict",))
    cards({"Unique records":f"{len(d):,}","Mean charges":f"${d.charges.mean():,.0f}",
           "Mean BMI":f"{d.bmi.mean():.1f}","Smokers":f"{d.smoker.eq('yes').mean():.1%}"})
    plot, detail = st.columns([2,1],gap="large")
    with plot:
        chart(px.scatter(d,x="age",y="charges",color="smoker",opacity=.68,labels=labels,
                         title="Charges by age",hover_data=["bmi","region"]))
    with detail:
        st.subheader("Smoking and charges")
        means = d.groupby("smoker").charges.mean()
        st.markdown(f"Average charges were **{means['yes']/means['no']:.1f} times as high** for smokers in this sample.")
        for key,label,color in [("yes","Smokers","#cf6135"),("no","Non-smokers","#107b79")]:
            st.html(f'<div class="barlabel">{label}<b>${means[key]:,.0f}</b></div><div class="track"><div style="background:{color};width:{100*means[key]/means.max()}%"></div></div>')
        st.button("Explore the data",icon=":material/arrow_forward:",on_click=go,args=("Analytics",))
    st.subheader("Model snapshot")
    cards({"Selected model":m["model"],"Test RMSE":f"${t['RMSE']:,.0f}","Test R²":round(t["R2"],3)})
    st.caption("Medical Cost Personal Dataset • 1,338 rows before removing one exact repeat.")
    st.link_button("View the executed analysis notebook",
                   "https://github.com/aryansingh1013/Medical-Insurance-Cost-Prediction/blob/main/notebooks/insurance_analysis.ipynb")
elif page=="Predict":
    with st.form("estimate"):
        st.subheader("Your profile")
        st.caption("Try the example profile or change the values to compare estimates.")
        a,b = st.columns(2,gap="large")
        age = a.slider("Age (years)",18,100,35)
        bmi = a.number_input("BMI (kg/m²)",0.,100.,26.,.1)
        children = a.number_input("Dependents",0,20,1)
        sex = b.radio("Gender as recorded",options("sex"),horizontal=True)
        smoker = b.radio("Smoker",options("smoker"),horizontal=True)
        region = b.selectbox("Region",options("region"))
        submit = st.form_submit_button("Predict Insurance Cost",type="primary",use_container_width=True)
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
        st.subheader("Estimated charges")
        cards({"Annual estimate":f"${value:,.2f}","Monthly equivalent":f"${value/12:,.2f}",
               "Group median":f"${group.median():,.0f}"})
        st.caption(f"Group median uses {len(group):,} records with the same smoking status. Monthly amount is annual divided by 12.")
elif page=="Analytics":
    st.button("Reset filters",icon=":material/restart_alt:",on_click=reset_filters)
    a,b = st.columns(2)
    lo,hi = a.slider("Age range",18,64,(18,64),key="years")
    low,high = b.slider("BMI range",15.,54.,(15.,54.),key="mass")
    f = d[d.age.between(lo,hi)&d.bmi.between(low,high)]
    for col,k in zip(st.columns(3),["smoker","sex","region"]):
        choice = col.multiselect(k.title(),options(k),options(k),key=k)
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
    distributions, relationships, geography = st.tabs(["Distributions","Cost drivers","Regions & correlations"])
    with distributions:
        for k in ["charges","age","bmi"]:
            chart(px.histogram(f,x=k,labels=labels,title=labels[k]+" distribution").update_yaxes(title="Records"))
    with relationships:
        for k in ["smoker","children","bmi","age"]:
            chart(px.box(f,x=k,y="charges",labels=labels,title="Charges by "+labels[k]))
            if k in ["age","bmi"]:
                chart(px.scatter(f,x=k,y="charges",color="smoker",labels=labels,title=labels[k]+" and charges"))
            else:
                st.write("Mean charges by group (USD) · "+" · ".join(f"{g} → {v:,.0f}" for g,v in f.groupby(k).charges.mean().items()))
    with geography:
        chart(px.imshow(f.corr(numeric_only=True),text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu",title="Pearson correlations"))
        reg = f.groupby("region",as_index=False).charges.mean().sort_values("charges")
        chart(px.bar(reg,x="region",y="charges",labels=labels,title="Mean charges by region"))
        st.caption(f"Regional means span ${reg.charges.max()-reg.charges.min():,.0f}. Differences may reflect the mix of people in each region.")

else:
    c,i,p = [read("outputs/"+k+".csv") for k in ["model_comparison","feature_importance","prediction_results"]]
    st.subheader("Held-out results")
    cards({"MAE":f"${t['MAE']:,.0f}", "MSE (USD²)":f"{t['MSE']:,.0f}",
           "RMSE":f"${t['RMSE']:,.0f}", "R²":f"{t['R2']:.3f}", "MAPE":f"{t['MAPE']:.2f}%"})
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
    for col,k in zip(st.columns(2),["RMSE","R2"]):
        with col:
            chart(px.bar(c,x="Model",y=k,color="Features",barmode="group",title=k+" by model"))
    fig = px.scatter(p,x="actual_charges",y="predicted_charges",title="Actual vs predicted charges",labels={"actual_charges":"Actual (USD)","predicted_charges":"Predicted (USD)"})
    v = p.actual_charges.max()
    fig.add_shape(type="line",x0=0,y0=0,x1=v,y1=v)
    chart(fig)
    chart(px.histogram(p,x="residual",title="Residuals",labels={"residual":"Actual minus predicted (USD)"}))
    chart(px.bar(i,x="increase",y="feature",error_x="std",orientation="h",title="Feature importance",labels={"increase":"RMSE increase (USD)"}))
    st.write("Larger increases indicate more reliance on that input, including derived features. Associations cannot establish cause. Demographic patterns can reproduce sampling bias.")
    st.subheader("Download results")
    for filename in ["prediction_results.csv","model_comparison.csv","feature_importance.csv"]:
        st.download_button("Download "+filename,(root/"outputs"/filename).read_bytes(),filename,"text/csv")

