import streamlit as st
import pandas as pd
import numpy as np
import datetime
from sklearn.ensemble import IsolationForest

# --- KNOWLEDGE BASE (MOCK RAG DATA) ---
KNOWLEDGE_BASE = {
    "Sinter Plant Exhaust Fan": {
        "manual": "Sinter Plant Main Exhaust Fan (Model: EF-990). Operating limits: Temp < 85°C, Vibration < 5.0 mm/s. High vibration typically indicates impeller unbalance, aerodynamic pulsation, or bearing degradation.",
        "sop": [
            "1. Isolate the power supply to the main exhaust fan motor following standard Lockout-Tagout procedures.",
            "2. Check bearing housing lubrication level and inspect for contamination.",
            "3. If vibration exceeds 6.5 mm/s, execute a vibration spectrum analysis.",
            "4. Inspect impeller blades for dust accumulation or uneven thermal wear."
        ],
        "spares": {"Bearing Assembly (SKF-232)": "2 units (Lead: 5 days)", "Impeller Blade Set": "0 units (Lead: 14 days)"}
    },
    "Blast Furnace Gas Compressor": {
        "manual": "Blast Furnace Gas Compressor (Model: BFC-450). Critical limits: Discharge Pressure < 4.2 bar, Bearing Temp < 95°C. High temperature indicates cooling jacket fouling or internal friction.",
        "sop": [
            "1. Check cooling water inlet valve position and verify flow rate exceeds 150 L/min.",
            "2. Inspect pressure relief valves for bypass leaking.",
            "3. Verify axial displacement of the rotor assembly using the proximity probes.",
            "4. If temp exceeds 100°C, initiate emergency plant bypass."
        ],
        "spares": {"Mechanical Seal Ring": "5 units (Lead: 2 days)", "Rotor Assembly": "1 unit (Lead: 30 days)"}
    }
}

# --- MACHINE LEARNING & DATA LOGIC ---
@st.cache_data
def generate_historical_data():
    """Generates synthetic operational sensor logs for model training."""
    np.random.seed(42)
    timestamps = [datetime.datetime.now() - datetime.timedelta(minutes=x*15) for x in range(500)]
    temp = np.random.normal(loc=70, scale=4, size=500)
    vibration = np.random.normal(loc=3.2, scale=0.5, size=500)
    
    df = pd.DataFrame({
        "Timestamp": timestamps[::-1],
        "Temperature_C": temp,
        "Vibration_mms": vibration
    })
    return df

@st.cache_resource
def train_model(df):
    """Trains an Isolation Forest for multivariate anomaly detection."""
    X = df[["Temperature_C", "Vibration_mms"]]
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X)
    return model

def evaluate_health(temp, vibration, op_hours, model):
    """Calculates Risk (Green/Yellow/Red status) and Remaining Useful Life (RUL)."""
    features = pd.DataFrame([[temp, vibration]], columns=["Temperature_C", "Vibration_mms"])
    is_anomaly = model.predict(features)[0] == -1
    
    temp_factor = max(0, (temp - 70) / 25) 
    vib_factor = max(0, (vibration - 3.2) / 4)
    total_stress = (temp_factor + vib_factor) / 2
    
    base_rul = max(0, 1200 - (op_hours - 4000))
    rul = max(1, int(base_rul / (1 + (total_stress * 5))))
    
    if temp >= 90 or vibration >= 7.0:
        return "CRITICAL (RED)", "Immediate Intervention Required", rul, is_anomaly
    elif temp >= 82 or vibration >= 5.0 or is_anomaly:
        return "HIGH (YELLOW)", "Schedule Work Order", rul, is_anomaly
    elif temp >= 76 or vibration >= 4.0:
        return "MEDIUM (YELLOW)", "Monitor Closely", rul, is_anomaly
    else:
        return "LOW (GREEN)", "Routine Monitoring", rul, is_anomaly

def simulate_rag(query, asset):
    """Simulates vector retrieval from Plant Manuals."""
    data = KNOWLEDGE_BASE[asset]
    q = query.lower()
    context = []
    
    if "manual" in q or "limit" in q: context.append(f"[Manual]: {data['manual']}")
    if "sop" in q or "fix" in q or "step" in q: context.append(f"[SOP]:\n" + "\n".join(data['sop']))
    if "spare" in q or "part" in q: context.append(f"[ERP Spares]: " + ", ".join([f"{k} - {v}" for k, v in data['spares'].items()]))
    
    if not context: context = [f"[Manual]: {data['manual']}", f"[SOP Snippet]: {data['sop'][0]}"]
    return "\n\n".join(context)

# --- USER INTERFACE ---
st.set_page_config(page_title="Maintenance Wizard", layout="wide")
st.title("🏭 Intelligent Maintenance Wizard")

hist_df = generate_historical_data()
model = train_model(hist_df)

st.sidebar.header("⚙️ Telemetry Controls")
asset = st.sidebar.selectbox("Select Plant Asset:", list(KNOWLEDGE_BASE.keys()))
op_hours = st.sidebar.slider("Operational Hours:", 4000, 5000, 4420)
temp = st.sidebar.slider("Temperature (°C):", 50, 120, 78)
vib = st.sidebar.slider("Vibration (mm/s):", 1.0, 12.0, 4.2)

risk, urgency, rul, is_anomaly = evaluate_health(temp, vib, op_hours, model)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Risk Level", risk)
col2.metric("Estimated RUL", f"{rul} Hrs")
col3.metric("Anomaly Detection", "DETECTED" if is_anomaly else "NORMAL")
col4.metric("Live Telemetry", f"{temp}°C | {vib}mm/s")

st.markdown("---")
dash_tab, chat_tab = st.tabs(["📊 Live Diagnostics Dashboard", "💬 Engineer Copilot"])

with dash_tab:
    st.subheader(f"Diagnostic Overview: {asset}")
    if "CRITICAL" in risk or "HIGH" in risk: st.error(f"⚠️ {urgency}")
    elif "MEDIUM" in risk: st.warning(f"🔔 {urgency}")
    else: st.success(f"✅ {urgency}")
    st.info(simulate_rag("manual repair spare", asset))

with chat_tab:
    if "messages" not in st.session_state: st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
            
    if user_query := st.chat_input("Ask for troubleshooting steps or spare parts..."):
        with st.chat_message("user"): st.markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})
        
        context = simulate_rag(user_query, asset)
        response = f"**System Context:** Temp {temp}°C, Vib {vib}mm/s. Level: {risk}.\n\n**Extracted Docs:**\n{context}"
        
        with st.chat_message("assistant"): st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})