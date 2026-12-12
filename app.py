import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# Alert if failure probability is 0.3 or more (chosen in the notebook:
# a missed failure costs more than a false alarm)
THRESHOLD = 0.3

st.set_page_config(page_title="Machine Fault Detection", layout="wide")


def prepare_features(X):
    """Same steps as the notebook: Type to numbers + 2 physics-based features."""
    X = X.copy()
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
    X["Power [W]"] = X["Torque [Nm]"] * X["Rotational speed [rpm]"] * 2 * 3.1416 / 60
    X["Temp diff [K]"] = X["Process temperature [K]"] - X["Air temperature [K]"]
    return X


@st.cache_resource  # train only once, not every time the page refreshes
def train_model():
    df = pd.read_csv("ai4i2020.csv")
    X = df.drop(columns=["UDI", "Product ID", "Machine failure",
                         "TWF", "HDF", "PWF", "OSF", "RNF"])
    X = prepare_features(X)
    y = df["Machine failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test


model, X_test, y_test = train_model()
test_probs = model.predict_proba(X_test)[:, 1]
test_pred = (test_probs >= THRESHOLD).astype(int)

# ---------------- Header ----------------
st.title("Machine Fault Detection – Predictive Maintenance")
st.write(
    "Predicts whether a machine is likely to fail, using sensor readings "
    "(temperature, speed, torque, tool wear). Random Forest model trained on the "
    f"AI4I 2020 dataset (10,000 records). Alert threshold: {THRESHOLD}."
)

# ---------------- Model performance ----------------
st.subheader("Model performance (on 2,000 unseen test machines)")
cm = confusion_matrix(y_test, test_pred)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Recall", f"{recall_score(y_test, test_pred):.2f}")
c2.metric("Precision", f"{precision_score(y_test, test_pred):.2f}")
c3.metric("F1 score", f"{f1_score(y_test, test_pred):.2f}")
c4.metric("Missed failures", int(cm[1, 0]))
c5.metric("False alarms", int(cm[0, 1]))

# ---------------- Check one machine ----------------
st.sidebar.header("Check a machine")
st.sidebar.write("Enter sensor readings:")
m_type = st.sidebar.selectbox("Product type", ["L", "M", "H"])
air = st.sidebar.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
process = st.sidebar.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
rpm = st.sidebar.slider("Rotational speed [rpm]", 1160, 2890, 1500)
torque = st.sidebar.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.1)
wear = st.sidebar.slider("Tool wear [min]", 0, 255, 100)

one_machine = pd.DataFrame([{
    "Type": m_type,
    "Air temperature [K]": air,
    "Process temperature [K]": process,
    "Rotational speed [rpm]": rpm,
    "Torque [Nm]": torque,
    "Tool wear [min]": wear,
}])
one_machine = prepare_features(one_machine)
prob = model.predict_proba(one_machine)[0, 1]

st.subheader("Result for the machine in the sidebar")
st.metric("Failure probability", f"{prob:.0%}")
if prob >= THRESHOLD:
    st.error("⚠️ ALERT: High chance of failure. Send for maintenance check.")
else:
    st.success("✅ Normal: no maintenance needed right now.")

# ---------------- Live monitoring (replay) ----------------
st.subheader("Live monitoring (simulated)")
st.write(
    "Replays 150 test machines one by one, as if readings were arriving from the "
    "factory floor. Red dots = alerts raised by the model."
)

if st.button("▶ Start monitoring"):
    n = 150
    probs = test_probs[:n]
    actual = y_test.iloc[:n].to_numpy()
    chart_area = st.empty()
    status_area = st.empty()
    alerts = 0
    caught = 0
    for i in range(n):
        if probs[i] >= THRESHOLD:
            alerts += 1
            if actual[i] == 1:
                caught += 1
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=probs[:i + 1], mode="lines", name="Failure probability"))
        alert_idx = [j for j in range(i + 1) if probs[j] >= THRESHOLD]
        fig.add_trace(go.Scatter(x=alert_idx, y=[probs[j] for j in alert_idx],
                                 mode="markers", marker=dict(color="red", size=10),
                                 name="Alert"))
        fig.add_hline(y=THRESHOLD, line_dash="dash", annotation_text="Threshold")
        fig.update_layout(xaxis_title="Machine number", yaxis_title="Failure probability",
                          yaxis_range=[0, 1], height=350, margin=dict(t=20))
        chart_area.plotly_chart(fig, key=f"live_{i}")
        status_area.write(
            f"Machines checked: {i + 1} | Alerts: {alerts} | "
            f"Real failures caught: {caught} of {int(actual[:i + 1].sum())}"
        )
        time.sleep(0.05)

# ---------------- Feature importance ----------------
st.subheader("Which readings matter most?")
imp = pd.Series(model.feature_importances_, index=X_test.columns).sort_values()
fig_imp = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h"))
fig_imp.update_layout(xaxis_title="Importance", height=350, margin=dict(t=20))
st.plotly_chart(fig_imp, key="importance")
