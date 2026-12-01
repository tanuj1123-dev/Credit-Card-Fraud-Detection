"""CreditGuard - Credit Card Fraud Detection & Risk Analytics prototype.
Run: streamlit run 9_streamlit_app.py
"""
from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, classification_report,
                             precision_recall_curve, roc_curve)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "fraud_detection_model.pkl"
SCALER_PATH = BASE / "scaler.pkl"
DATA_PATH = BASE / "data_cleaned.csv"
X_TEST_PATH = BASE / "X_test_scaled.csv"
Y_TEST_PATH = BASE / "y_test.csv"
FEATURES = ["amount", "time", "merchant_type", "card_type", "international"]
CARD_LABELS = {0: "Debit", 1: "Credit", 2: "Prepaid"}

st.set_page_config(page_title="CreditGuard | Fraud Intelligence", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: radial-gradient(circle at 85% 0%, #172b46 0, #0b1220 38%, #080e19 100%); }
[data-testid="stSidebar"] { background: #0b1422; border-right: 1px solid #26364b; }
.block-container { padding-top: 1.7rem; padding-bottom: 2rem; max-width: 1500px; }
.hero { padding: 1.25rem 1.5rem; border: 1px solid #2b405b; border-radius: 18px; background: linear-gradient(115deg,rgba(25,48,76,.95),rgba(15,27,44,.92)); margin-bottom: 1rem; }
.eyebrow { color:#78a9df; font-size:.76rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
.hero h1 { margin:.2rem 0; font-size:2rem; color:#f3f7fc; }
.hero p { color:#aebed1; margin:0; }
.kpi { border:1px solid #293d55; background:linear-gradient(145deg,#14243a,#101b2b); padding:1rem 1.1rem; border-radius:15px; min-height:112px; }
.kpi-label { color:#9eb0c6; font-size:.83rem; }
.kpi-value { color:#f4f7fb; font-size:1.7rem; font-weight:750; margin-top:.35rem; }
.kpi-note { color:#7f9ab8; font-size:.75rem; margin-top:.1rem; }
.panel { border:1px solid #293d55; background:rgba(17,29,45,.85); border-radius:15px; padding:1rem 1.1rem; }
.small-muted { color:#9aacc2; font-size:.86rem; }
div.stButton > button { border-radius:10px; border:1px solid #3d6da0; background:linear-gradient(100deg,#2463a2,#347fc0); color:white; font-weight:650; }
[data-testid="stMetric"] { background:#14243a; border:1px solid #293d55; border-radius:13px; padding:12px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()
    xt = pd.read_csv(X_TEST_PATH) if X_TEST_PATH.exists() else pd.DataFrame()
    yt = pd.read_csv(Y_TEST_PATH).squeeze() if Y_TEST_PATH.exists() else pd.Series(dtype=int)
    return data, xt, yt

try:
    model, scaler = load_assets()
except Exception as exc:
    st.error(f"Could not load model/scaler: {exc}")
    st.info("Run steps 1–6 from the project folder, then restart Streamlit.")
    st.stop()

data, X_test, y_test = load_data()
if "history" not in st.session_state:
    st.session_state.history = []

# Evaluate from the saved held-out test set, never from hard-coded numbers.
metrics = None
if not X_test.empty and len(y_test):
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, test_prob) if y_test.nunique() > 1 else float("nan"),
        "pr_auc": average_precision_score(y_test, test_prob) if y_test.nunique() > 1 else float("nan"),
        "cm": confusion_matrix(y_test, test_pred),
        "prob": test_prob,
        "pred": test_pred,
    }

with st.sidebar:
    st.markdown("# 🛡️ CreditGuard")
    st.caption("Fraud intelligence • Academic prototype")
    page = st.radio("WORKSPACE", ["Overview", "Analyze Transaction", "Bulk Analysis", "Model Performance", "Project & Methodology"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.success("Model and scaler loaded")
    st.caption(f"Algorithm: {type(model).__name__}")
    st.caption("Decision threshold: 0.50")
    st.markdown("---")
    st.caption("Demo prototype — predictions are not verified bank decisions.")


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">CREDITGUARD / RISK ANALYTICS</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def kpi(label, value, note):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)

def risk_label(prob):
    if prob >= 0.60: return "HIGH", "Fraud-risk alert"
    if prob >= 0.30: return "MEDIUM", "Manual review suggested"
    return "LOW", "Lower model-estimated risk"

def predict_frame(frame):
    clean = frame[FEATURES].copy()
    scaled = scaler.transform(clean)
    probs = model.predict_proba(scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)
    out = frame.copy()
    out["fraud_probability"] = probs
    out["risk_level"] = [risk_label(p)[0] for p in probs]
    out["model_prediction"] = np.where(preds == 1, "FRAUD RISK", "LOWER RISK")
    return out

if page == "Overview":
    total = len(data) if not data.empty else 0
    fraud_n = int((data["fraud"] == 1).sum()) if total and "fraud" in data else 0
    genuine_n = int((data["fraud"] == 0).sum()) if total and "fraud" in data else 0
    fraud_pct = fraud_n / total * 100 if total else 0
    hero("Fraud Detection & Risk Analytics", "A machine-learning workflow for identifying suspicious transaction patterns.")
    cols = st.columns(4)
    with cols[0]: kpi("TRANSACTIONS IN DATASET", f"{total:,}", "Loaded from data_cleaned.csv")
    with cols[1]: kpi("FRAUD-LABELLED", f"{fraud_n:,}", f"{fraud_pct:.2f}% of this dataset")
    with cols[2]: kpi("GENUINE-LABELLED", f"{genuine_n:,}", "Dataset class labels")
    with cols[3]: kpi("TEST SET", f"{len(y_test):,}", "Held-out records")
    st.write("")
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Class distribution")
        if total and "fraud" in data:
            counts = data["fraud"].map({0:"Genuine",1:"Fraud"}).value_counts()
            fig, ax = plt.subplots(figsize=(6,3.3)); fig.patch.set_alpha(0); ax.set_facecolor("#111d2d")
            ax.bar(counts.index, counts.values, color=["#3988c9" if x=="Genuine" else "#ef626c" for x in counts.index])
            ax.set_ylabel("Transactions", color="#c6d4e4"); ax.tick_params(colors="#c6d4e4"); ax.spines[:].set_color("#43566d")
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        else: st.info("Dataset file not found. Run preprocessing first.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Held-out model snapshot")
        if metrics:
            a,b = st.columns(2); a.metric("Accuracy", f"{metrics['accuracy']:.1%}"); b.metric("Fraud recall", f"{metrics['recall']:.1%}")
            a,b = st.columns(2); a.metric("Precision", f"{metrics['precision']:.1%}"); b.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
            st.caption("Calculated live from saved test labels and predictions at a 0.50 threshold.")
        else: st.warning("Saved test set unavailable; run model evaluation workflow.")
        st.markdown('</div>', unsafe_allow_html=True)
    st.info("Dataset note: this project currently uses a synthetically generated 5,000-row dataset. Metrics describe this dataset only; they do not establish real-world banking performance.")

elif page == "Analyze Transaction":
    hero("Single Transaction Analysis", "Enter the five features used by the current trained model.")
    st.caption("These fields belong to the project's synthetic dataset schema; they are not verified bank-provided attributes.")
    with st.form("single_prediction"):
        c1,c2 = st.columns(2)
        with c1:
            amount = st.number_input("Transaction amount (₹)", min_value=1.0, max_value=100000.0, value=2500.0, step=100.0)
            hour = st.slider("Hour of day", 0, 23, 14, format="%d:00")
            merchant = st.selectbox("Merchant category code (synthetic)", [1,2,3,4,5])
        with c2:
            card = st.selectbox("Card type (synthetic)", [0,1,2], format_func=lambda x:CARD_LABELS[x])
            international = st.selectbox("International flag", [0,1], format_func=lambda x:"Yes" if x else "No")
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🛡️ Analyze transaction", use_container_width=True)
    if submitted:
        row = pd.DataFrame([[amount,hour,merchant,card,international]], columns=FEATURES)
        result = predict_frame(row).iloc[0]
        prob = float(result["fraud_probability"]); level, desc = risk_label(prob)
        st.session_state.history.insert(0, {"time":pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "amount":amount, "hour":hour, "fraud_probability":prob, "risk_level":level, "model_prediction":result["model_prediction"]})
        st.markdown("---")
        a,b,c = st.columns(3)
        with a: kpi("MODEL-ESTIMATED FRAUD PROBABILITY", f"{prob:.1%}", "Probability output; not a confirmed fraud verdict")
        with b: kpi("RISK BAND", level, desc)
        with c: kpi("MODEL CLASS", str(result["model_prediction"]), "0.50 classification threshold")
        st.progress(min(max(prob,0.0),1.0))
        if level == "HIGH": st.error("High-risk model output. A real payment workflow would require independent verification.")
        elif level == "MEDIUM": st.warning("Medium-risk model output. Consider manual review in this demonstration.")
        else: st.success("Lower-risk model output. This does not guarantee the transaction is genuine.")
        st.subheader("Input summary")
        st.dataframe(row, use_container_width=True, hide_index=True)

elif page == "Bulk Analysis":
    hero("Bulk Transaction Screening", "Upload a CSV with the five feature columns and download scored results.")
    st.markdown("Required columns: `amount`, `time`, `merchant_type`, `card_type`, `international`.")
    sample = pd.DataFrame([[1200,10,2,1,0],[8500,2,1,0,1]], columns=FEATURES)
    st.download_button("Download sample CSV template", sample.to_csv(index=False).encode("utf-8"), "creditguard_upload_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    if uploaded:
        try:
            frame = pd.read_csv(uploaded)
            missing = [c for c in FEATURES if c not in frame.columns]
            if missing: st.error("Missing required columns: " + ", ".join(missing))
            elif frame.empty: st.warning("The uploaded CSV has no rows.")
            elif not all(pd.api.types.is_numeric_dtype(frame[c]) for c in FEATURES): st.error("All five model input columns must be numeric.")
            elif frame[FEATURES].isnull().any().any(): st.error("Missing values found in required columns. Clean the file and upload again.")
            else:
                scored = predict_frame(frame)
                st.success(f"Scored {len(scored):,} transactions.")
                a,b,c = st.columns(3)
                a.metric("High risk", int((scored.risk_level=="HIGH").sum()))
                b.metric("Medium risk", int((scored.risk_level=="MEDIUM").sum()))
                c.metric("Low risk", int((scored.risk_level=="LOW").sum()))
                st.dataframe(scored, use_container_width=True, hide_index=True)
                st.download_button("Download scored transactions", scored.to_csv(index=False).encode("utf-8"), "creditguard_predictions.csv", "text/csv")
        except Exception as exc: st.error(f"Could not process CSV: {exc}")
    st.caption("Bulk predictions are model outputs only. They are not confirmed fraud cases.")

elif page == "Model Performance":
    hero("Model Performance & Diagnostics", "Evaluation uses the saved held-out test set, which retains its original class distribution.")
    if not metrics:
        st.warning("Test data unavailable. Run steps 4–7 to regenerate evaluation files.")
    else:
        c = st.columns(5)
        for col,label,key in zip(c,["Accuracy","Precision","Recall","F1 score","ROC-AUC"],["accuracy","precision","recall","f1","roc_auc"]): col.metric(label, f"{metrics[key]:.3f}")
        st.metric("PR-AUC / Average Precision", f"{metrics['pr_auc']:.3f}")
        left,right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            fig,ax=plt.subplots(figsize=(5,4)); sns.heatmap(metrics["cm"],annot=True,fmt="d",cmap="Blues",xticklabels=["Genuine","Fraud"],yticklabels=["Genuine","Fraud"],ax=ax)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with right:
            st.subheader("ROC curve")
            fpr,tpr,_=roc_curve(y_test,metrics["prob"]); fig,ax=plt.subplots(figsize=(5,4)); ax.plot(fpr,tpr,label=f"ROC-AUC = {metrics['roc_auc']:.3f}"); ax.plot([0,1],[0,1],"--",color="gray"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(); ax.grid(alpha=.2); st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.subheader("Precision–Recall curve")
        precision,recall,_=precision_recall_curve(y_test,metrics["prob"]); fig,ax=plt.subplots(figsize=(8,3.5)); ax.plot(recall,precision); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.grid(alpha=.2); st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.subheader("Confusion matrix interpretation")
        tn,fp,fn,tp=metrics["cm"].ravel(); a,b,c,d=st.columns(4)
        a.metric("True negatives",int(tn)); b.metric("False positives",int(fp)); c.metric("False negatives",int(fn)); d.metric("True positives",int(tp))
        st.caption("Threshold = 0.50. For imbalanced fraud datasets, precision, recall and PR-AUC are more informative than accuracy alone.")
        if hasattr(model,"feature_importances_"):
            st.subheader("Feature importance")
            imp=pd.Series(model.feature_importances_,index=FEATURES).sort_values()
            fig,ax=plt.subplots(figsize=(8,3.5)); imp.plot(kind="barh",ax=ax,color="#438dcc"); ax.set_xlabel("Random Forest importance"); st.pyplot(fig,use_container_width=True); plt.close(fig)

elif page == "Project & Methodology":
    hero("Project Methodology", "How the current academic prototype is built, trained and evaluated.")
    st.subheader("Current dataset schema")
    st.dataframe(pd.DataFrame({"Feature":FEATURES+["fraud"],"Meaning":["Transaction amount in ₹ (synthetic)","Hour of day (0–23)","Generated merchant category code (1–5)","Generated card type code (0–2)","Generated international flag (0/1)","Target label: 0 genuine / 1 fraud"]}),use_container_width=True,hide_index=True)
    st.subheader("Machine learning workflow")
    steps=[("1. Data generation","Create 5,000 synthetic rows with 95% genuine and 5% fraud labels."),("2. Preprocessing","Check missing values, duplicates and basic data validity."),("3. EDA","Explore class distribution and feature patterns."),("4. Train/test split + SMOTE","Split first; apply SMOTE to training data only."),("5. Feature scaling","Fit StandardScaler on training data and transform test data."),("6. Random Forest","Train 100 decision trees with class weighting."),("7. Evaluation","Measure accuracy, precision, recall, F1, ROC-AUC and confusion matrix."),("8. Prediction","Return a model-estimated fraud probability."),("9. Streamlit interface","Provide single-record and bulk CSV analysis.")]
    for title,desc in steps:
        with st.expander(title): st.write(desc)
    st.warning("Limitations: the included dataset is synthetic and contains only five simplified features. It cannot validate real banking fraud performance. No live bank/card network is connected; the app does not block payments or confirm fraud.")
    st.subheader("Recent predictions in this session")
    if st.session_state.history:
        hist=pd.DataFrame(st.session_state.history); st.dataframe(hist,use_container_width=True,hide_index=True)
        st.download_button("Download session history",hist.to_csv(index=False).encode("utf-8"),"creditguard_session_history.csv","text/csv")
    else: st.caption("No single-transaction predictions have been made in this session yet.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#8296ad;font-size:.8rem'>CREDITGUARD • Academic fraud-risk analytics prototype • Not connected to any financial institution</div>",unsafe_allow_html=True)
