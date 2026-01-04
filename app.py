# ---------------- IMPORTS ----------------
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Heart Disease Prediction", page_icon="🫀", layout="wide")

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center;'>🫀 Heart Disease Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;color:gray;'>Government Healthcare Decision Support</h4>", unsafe_allow_html=True)
st.markdown("---")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data(file):
    df = pd.read_excel(file)
    # Rename columns for consistency (adjust according to your Excel)
    df = df.rename(columns={
        "Gender (1=Male,0=Female)": "Gender",
        "BloodPressure": "BP",
        "HeartRate": "HeartRate",
        "Cholesterol": "Cholesterol",
        "HeartDisease (1=Yes,0=No)": "Disease"
    })
    
    # Ensure Name column exists
    if "Name" not in df.columns:
        df["Name"] = ["Patient " + str(i+1) for i in range(len(df))]
    
    # Ensure Disease column exists
    if "Disease" not in df.columns:
        df['Disease'] = 0
        # Simple risk conditions
        df.loc[(df['Age'] > 50) & (df['BP'] > 140), 'Disease'] = 1
        df.loc[df['Cholesterol'] > 240, 'Disease'] = 1
        df.loc[df['HeartRate'] > 100, 'Disease'] = 1
    return df

df = load_data(r"C:\Users\Daksht\Desktop\my_app\heart_disease_dataset_1000.xlsx")


# ---------------- MODEL ----------------
@st.cache_data
def train_model(df):
    X = df[["Age", "Gender", "BP", "Cholesterol", "HeartRate"]]
    y = df["Disease"]
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model

model = train_model(df)

# ---------------- SIDEBAR ----------------
st.sidebar.header("🏥 Patient Selection")

# Select patient
patient_name = st.sidebar.selectbox("Select Patient", df["Name"].tolist())
selected_patient = df[df["Name"] == patient_name].iloc[0]

# Editable inputs
st.sidebar.markdown("### Edit Patient Details (Optional)")
age = st.sidebar.slider("Age", int(df["Age"].min()), int(df["Age"].max()), int(selected_patient["Age"]))
gender = st.sidebar.selectbox("Gender", ["Male", "Female"], index=0 if selected_patient["Gender"]==1 else 1)
bp = st.sidebar.slider("Blood Pressure", int(df["BP"].min()), int(df["BP"].max()), int(selected_patient["BP"]))
chol = st.sidebar.slider("Cholesterol", int(df["Cholesterol"].min()), int(df["Cholesterol"].max()), int(selected_patient["Cholesterol"]))
hr = st.sidebar.slider("Heart Rate", int(df["HeartRate"].min()), int(df["HeartRate"].max()), int(selected_patient["HeartRate"]))

gender_val = 1 if gender == "Male" else 0

input_df = pd.DataFrame({
    "Age": [age],
    "Gender": [gender_val],
    "BP": [bp],
    "Cholesterol": [chol],
    "HeartRate": [hr]
})

# ---------------- PREDICTION ----------------
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1] * 100

st.subheader(f"🧪 Prediction Result for {patient_name}")
if prediction == 1:
    st.error(f"⚠️ {patient_name} has HIGH RISK of Heart Disease ({probability:.1f}%)")
else:
    st.success(f"✅ {patient_name} has LOW RISK of Heart Disease ({100-probability:.1f}%)")

# ---------------- LIVE VISUALS ----------------
col1, col2 = st.columns(2)

# 1️⃣ Live Risk Probability Bar
with col1:
    st.subheader("📊 Live Risk Probability")
    fig, ax = plt.subplots()
    ax.bar(["No Disease", "Disease"], [100-probability, probability], color=["green", "red"])
    ax.set_ylabel("Probability (%)")
    for i, val in enumerate([100-probability, probability]):
        ax.text(i, val + 1, f"{val:.1f}%", ha='center', fontweight='bold')
    st.pyplot(fig)

# 2️⃣ Feature Contribution Radar
with col2:
    st.subheader("📡 Feature Contribution Radar")
    categories = ["Age", "BP", "Cholesterol", "HeartRate", "Gender"]
    values = [age, bp, chol, hr, gender_val]
    values_norm = np.array(values)/np.array([df["Age"].max(), df["BP"].max(), df["Cholesterol"].max(), df["HeartRate"].max(), 1])
    values_norm = np.append(values_norm, values_norm[0])
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(5,5), subplot_kw=dict(polar=True))
    ax.plot(angles, values_norm, color="red", linewidth=2, marker='o')
    ax.fill(angles, values_norm, color="red", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_yticklabels([])
    st.pyplot(fig)

# 3️⃣ Age vs Risk Bubble Plot
st.subheader("📊 Live Age vs Risk Bubble Plot")
X_dataset = df[["Age","Gender","BP","Cholesterol","HeartRate"]]
dataset_probs = model.predict_proba(X_dataset)[:,1] * 100
fig, ax = plt.subplots()
ax.scatter(df["Age"], dataset_probs, s=df["HeartRate"]/2, alpha=0.5, color="green", label="Other Patients")
ax.scatter(age, probability, color="red", s=200, label=f"{patient_name} (Current)")
ax.set_xlabel("Age")
ax.set_ylabel("Predicted Risk (%)")
ax.set_title("Age vs Heart Disease Risk")
ax.legend()
st.pyplot(fig)

# 4️⃣ Gender Distribution & Risk
st.subheader("📊 Gender Distribution & Risk")
df["Gender_Label"] = df["Gender"].apply(lambda x: "Male" if x==1 else "Female")
df["Predicted_Risk"] = model.predict_proba(X_dataset)[:,1] * 100
high_risk = df[df["Predicted_Risk"]>=50].groupby("Gender_Label").size()
low_risk = df[df["Predicted_Risk"]<50].groupby("Gender_Label").size()
labels = ["Male - High Risk", "Male - Low Risk", "Female - High Risk", "Female - Low Risk"]
sizes = [
    high_risk.get("Male",0),
    low_risk.get("Male",0),
    high_risk.get("Female",0),
    low_risk.get("Female",0)
]
colors = ["red","lightblue","red","pink"]
fig, ax = plt.subplots()
ax.pie(sizes, labels=labels, autopct="%1.0f%%", colors=colors, startangle=90)
ax.set_title("Gender Distribution with Heart Disease Risk")
st.pyplot(fig)

male_avg = df[df["Gender_Label"]=="Male"]["Predicted_Risk"].mean()
female_avg = df[df["Gender_Label"]=="Female"]["Predicted_Risk"].mean()
if male_avg > female_avg:
    st.info("⚠️ Male patients have a higher average heart disease risk than female patients.")
elif female_avg > male_avg:
    st.info("⚠️ Female patients have a higher average heart disease risk than male patients.")
else:
    st.info("✅ Male and Female patients have similar average heart disease risk.")

# ---------------- DATA VIEW ----------------
with st.expander("📁 View Full Dataset"):
    st.dataframe(df)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("<p style='text-align:center;color:gray;'>M.Tech CS | Live ML Healthcare Dashboard</p>", unsafe_allow_html=True)
