import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="ClimateWise", layout="wide")

st.title("ClimateWise — Local Weather & Heat Pattern Predictor")
st.warning(
    "Educational estimation tool only. Not an official weather forecast "
    "or heat-health warning system."
)

# 1. Load data
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["month", "humidity", "rainfall", "temperature"])
    return df.sort_values("date")

uploaded_file = st.file_uploader("Upload a weather CSV (optional)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["month", "humidity", "rainfall", "temperature"]).sort_values("date")
else:
    df = load_data("data/sample_weather.csv")

# 2. Historical trend chart
st.subheader("Historical Temperature Trend")
fig, ax = plt.subplots(figsize=(9, 3.5))
sns.lineplot(data=df, x="date", y="temperature", marker="o", ax=ax)
ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
st.pyplot(fig)

# 3. Train & compare models
features = ["month", "humidity", "rainfall"]
target = "temperature"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

lr_model = LinearRegression().fit(X_train, y_train)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

def metrics_row(name: str, model):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    return {"Model": name, "MAE (°C)": round(mae, 2), "RMSE (°C)": round(rmse, 2), "R²": round(r2, 3)}

st.subheader("Model Evaluation (Held-out Test Set)")
eval_df = pd.DataFrame([
    metrics_row("Linear Regression", lr_model),
    metrics_row("Random Forest", rf_model),
])
st.dataframe(eval_df, use_container_width=True)

# 4. Interactive estimation panel
st.subheader("Try an Educational Temperature Estimate")
col1, col2, col3, col4 = st.columns(4)
with col1:
    month = st.slider("Month", 1, 12, 5)
with col2:
    humidity = st.slider("Humidity (%)", 10, 100, 60)
with col3:
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, value=20.0)
with col4:
    model_choice = st.selectbox("Model", ["Random Forest", "Linear Regression"])

sample_input = pd.DataFrame([{"month": month, "humidity": humidity, "rainfall": rainfall}])
chosen_model = rf_model if model_choice == "Random Forest" else lr_model
estimate = chosen_model.predict(sample_input)[0]

st.metric(label=f"Estimated Temperature ({model_choice})", value=f"{estimate:.1f} °C")

