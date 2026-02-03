import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURATION ---
st.set_page_config(
    page_title="PediaCare Connect 🇴🇲", 
    layout="wide", 
    initial_sidebar_state="expanded",
    menu_items={
        'About': "PediaCare Connect - Longitudinal Pediatric Monitoring Platform for Oman"
    }
)

# --- ULTRA ENHANCED CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }
    
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        margin-top: 1rem;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
    }
    
    /* Headers */
    .main-header {
        font-size: 3.5rem; 
        font-weight: 900; 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center; 
        margin-bottom: 10px;
        letter-spacing: -1px;
        position: relative;
    }
    
    .main-header::after {
        content: '';
        position: absolute;
        bottom: -10px;
        left: 50%;
        transform: translateX(-50%);
        width: 100px;
        height: 4px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 2px;
    }
    
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2c3e50;
        margin: 35px 0 20px 0;
        padding-bottom: 10px;
        border-bottom: 3px solid #667eea;
        position: relative;
    }
    
    .section-header::before {
        content: '';
        position: absolute;
        bottom: -3px;
        left: 0;
        width: 60px;
        height: 3px;
        background: #764ba2;
    }
    
    /* Patient Cards - Enhanced */
    .patient-card {
        border-radius: 16px; 
        padding: 24px; 
        margin: 12px 0; 
        background: white;
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        border: 2px solid transparent;
        position: relative;
        overflow: hidden;
    }
    
    .patient-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 6px;
        height: 100%;
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        transition: width 0.3s ease;
    }
    
    .patient-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.3);
        border-color: #667eea;
    }
    
    .patient-card:hover::before {
        width: 100%;
        opacity: 0.05;
    }
    
    .status-critical {
        background: linear-gradient(135deg, #fff 0%, #ffe5e5 100%);
        border-color: #e74c3c;
    }
    
    .status-critical::before {
        background: linear-gradient(180deg, #e74c3c 0%, #c0392b 100%);
    }
    
    .status-moderate {
        background: linear-gradient(135deg, #fff 0%, #fff8e5 100%);
        border-color: #f39c12;
    }
    
    .status-moderate::before {
        background: linear-gradient(180deg, #f39c12 0%, #e67e22 100%);
    }
    
    .status-stable {
        background: linear-gradient(135deg, #fff 0%, #e8f8f0 100%);
        border-color: #27ae60;
    }
    
    .status-stable::before {
        background: linear-gradient(180deg, #27ae60 0%, #229954 100%);
    }
    
    /* Pulse Animation for Critical Alerts */
    @keyframes pulse-glow {
        0%, 100% { 
            box-shadow: 0 0 0 0 rgba(231, 76, 60, 0.7),
                        0 8px 20px rgba(0,0,0,0.08);
        }
        50% { 
            box-shadow: 0 0 0 20px rgba(231, 76, 60, 0),
                        0 12px 30px rgba(231, 76, 60, 0.3);
        }
    }
    
    .pulse-active {
        animation: pulse-glow 2s infinite;
        border: 3px solid #e74c3c !important;
    }
    
    /* Alert Banner */
    .alert-banner {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        color: white;
        padding: 24px 30px;
        border-radius: 16px;
        margin-bottom: 25px;
        text-align: center;
        font-weight: 700;
        font-size: 1.3rem;
        box-shadow: 0 10px 30px rgba(231, 76, 60, 0.4);
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 20px;
        animation: slideDown 0.5s ease-out;
    }
    
    @keyframes slideDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .alert-icon {
        font-size: 3rem;
        animation: bounce 1s infinite;
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }

    /* Info Box - Glassmorphism */
    .info-box {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.9) 0%, rgba(118, 75, 162, 0.9) 100%);
        backdrop-filter: blur(10px);
        color: white;
        padding: 25px;
        border-radius: 16px;
        margin: 25px 0;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    .info-box h4 {
        margin-top: 0;
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 12px;
    }

    /* Stat Box */
    .stat-box {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, white 0%, #f8f9fa 100%);
        border-radius: 16px;
        box-shadow: 0 6px 16px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        border: 1px solid rgba(102, 126, 234, 0.1);
    }
    
    .stat-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(102, 126, 234, 0.2);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .stat-label {
        font-size: 0.85rem;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 30px;
        font-size: 0.85rem;
        font-weight: 700;
        margin: 3px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        transition: all 0.3s ease;
    }
    
    .badge:hover {
        transform: scale(1.05);
    }
    
    .badge-critical { 
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        color: white; 
    }
    
    .badge-warning { 
        background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%);
        color: white; 
    }
    
    .badge-success { 
        background: linear-gradient(135deg, #27ae60 0%, #229954 100%);
        color: white; 
    }
    
    /* Metric Card */
    .metric-card {
        background: linear-gradient(135deg, white 0%, #f8f9fa 100%);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
        margin: 12px 0;
        transition: all 0.3s ease;
        border: 2px solid transparent;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.2);
        border-color: #667eea;
    }
    
    .metric-value {
        font-size: 3rem;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
    
    /* Message Bubbles */
    .message-bubble {
        background: white;
        border-radius: 16px;
        padding: 18px 22px;
        margin: 12px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        position: relative;
        animation: fadeInUp 0.5s ease-out;
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .message-hospital {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        border-left: 5px solid #2196f3;
    }
    
    .message-family {
        background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%);
        border-left: 5px solid #9c27b0;
    }
    
    .message-school {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border-left: 5px solid #ff9800;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        border: 2px solid transparent;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        padding-top: 2rem;
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Charts Enhancement */
    .js-plotly-plot {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Loading Animation */
    .loading-spinner {
        border: 4px solid #f3f3f3;
        border-top: 4px solid #667eea;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 20px auto;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Timeline Item */
    .timeline-item {
        position: relative;
        padding-left: 30px;
        margin-bottom: 25px;
    }
    
    .timeline-item::before {
        content: '';
        position: absolute;
        left: 0;
        top: 5px;
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: 3px solid white;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
    }
    
    .timeline-item::after {
        content: '';
        position: absolute;
        left: 7px;
        top: 21px;
        width: 2px;
        height: calc(100% + 10px);
        background: linear-gradient(180deg, rgba(102, 126, 234, 0.3) 0%, transparent 100%);
    }
    
    /* Responsive adjustments */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2.5rem;
        }
        
        .section-header {
            font-size: 1.4rem;
        }
        
        .patient-card {
            padding: 16px;
        }
    }
</style>
""", unsafe_allow_html=True)

# --- 1. DATA GENERATION (10 PATIENTS) ---

@st.cache_data
def generate_cohort_data(n_patients=10, days=7):
    np.random.seed(42)
    date_range = pd.date_range(start=datetime.now() - timedelta(days=days), end=datetime.now(), freq='H')
    
    profiles = []
    conditions = ['T1D (Diabetes)', 'Asthma', 'Obesity', 'Food Allergies']
    names = ['Layla', 'Omar', 'Fatima', 'Ahmed', 'Noor', 'Saif', 'Hana', 'Khalid', 'Amira', 'Rashid']
    
    for i in range(n_patients):
        age = np.random.randint(6, 16)
        cond = np.random.choice(conditions)
        name = names[i] if i < len(names) else f"Patient_{chr(65+i)}"
        profiles.append({"id": i, "name": name, "age": age, "condition": cond})
    
    df_list = []
    
    dust_start = int(len(date_range) * 0.3)
    dust_end = int(len(date_range) * 0.35)
    heat_start = int(len(date_range) * 0.7)
    heat_end = int(len(date_range) * 0.75)

    for i, profile in enumerate(profiles):
        glucose_base = 100 + np.random.normal(0, 10)
        peak_flow_base = 250 + np.random.normal(0, 20) 
        
        for idx, ts in enumerate(date_range):
            pm10 = 20 + np.random.normal(0, 5)
            temp = 30 + np.random.normal(0, 2)
            event_label = "Normal"
            
            if dust_start <= idx <= dust_end:
                pm10 += 150
                event_label = "Dust Storm (Shamal)"
            if heat_start <= idx <= heat_end:
                temp += 10
                event_label = "Heatwave"

            g_val = glucose_base + 20 * np.sin(idx * 0.1) + np.random.normal(0, 10)
            pf_val = peak_flow_base + np.random.normal(0, 5)
            hr_val = 80 + np.random.normal(0, 5)

            if profile['condition'] == 'Asthma' and event_label == "Dust Storm (Shamal)":
                pf_val -= 80
            if profile['condition'] == 'T1D (Diabetes)' and event_label == "Heatwave":
                g_val += 40
            
            df_list.append({
                "patient_id": profile['id'],
                "name": profile['name'],
                "age": profile['age'],
                "condition": profile['condition'],
                "timestamp": ts,
                "glucose": g_val,
                "peak_flow": pf_val,
                "heart_rate": hr_val,
                "pm10": pm10,
                "temperature": temp,
                "event": event_label
            })
            
    return pd.DataFrame(df_list), profiles

df_cohort, patient_profiles = generate_cohort_data()

# --- 2. AI ENGINE ---

@st.cache_resource
def train_cohort_ai():
    features = ['glucose', 'peak_flow', 'pm10', 'temperature', 'heart_rate']
    X = df_cohort[features]
    
    y = []
    for i in range(len(X)):
        risk = 0
        if X.iloc[i]['glucose'] > 180 or X.iloc[i]['glucose'] < 70: risk += 1
        if X.iloc[i]['peak_flow'] < 200 or X.iloc[i]['pm10'] > 150: risk += 1
        y.append(min(risk, 2))
    
    y = np.array(y)
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model

model_cohort = train_cohort_ai()

# --- 3. ALERT SYSTEM SIMULATION ---
@st.cache_data
def generate_alert_thread():
    alerts = [
        {
            "timestamp": datetime.now() - timedelta(hours=3, minutes=15),
            "sender": "Hospital",
            "message": "🚨 ALERT: Layla's glucose level reached 220 mg/dL at 14:30. Recommend checking ketones and adjusting insulin dose.",
            "status": "critical",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(hours=2, minutes=45),
            "sender": "Family",
            "message": "Message received. We just checked - ketones are moderate (1.2 mmol/L). Gave correction dose of 3 units. She didn't eat much at lunch.",
            "status": "info",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(hours=2, minutes=30),
            "sender": "Hospital",
            "message": "Thank you for the update. Please monitor every 2 hours and report back. Encourage water intake. Was there unusual physical activity today?",
            "status": "info",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(hours=2, minutes=10),
            "sender": "School",
            "message": "School nurse here - Layla participated in outdoor PE this morning (40 min). Temperature was 38°C. We gave her extra water breaks.",
            "status": "info",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(hours=1, minutes=50),
            "sender": "Hospital",
            "message": "✅ That explains the spike - heat + exercise stress. AI correlation confirms: 38°C ambient temp increases glucose variability by 15-20%. Continue monitoring.",
            "status": "success",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(hours=1, minutes=20),
            "sender": "Family",
            "message": "Update: Glucose now at 165 mg/dL. Ketones down to 0.6. She's drinking well and resting. Should we give a snack?",
            "status": "success",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(hours=1),
            "sender": "Hospital",
            "message": "Excellent progress! Yes, give a small protein snack (cheese/nuts). XAI model predicts stabilization within 2 hours. Next check at 18:00.",
            "status": "success",
            "patient": "Layla"
        },
        {
            "timestamp": datetime.now() - timedelta(minutes=15),
            "sender": "Family",
            "message": "Perfect! She had cheese and almonds. Feeling much better. Thank you for the quick response and AI insights! 🙏",
            "status": "success",
            "patient": "Layla"
        }
    ]
    return pd.DataFrame(alerts)

alert_thread = generate_alert_thread()

# --- GLOBAL DATA PREP ---
latest_data = df_cohort.groupby('patient_id').last().reset_index()
X_latest = latest_data[['glucose', 'peak_flow', 'pm10', 'temperature', 'heart_rate']]
risks = model_cohort.predict(X_latest)
latest_data['risk_level'] = ['Stable' if r==0 else 'Moderate' if r==1 else 'Critical' for r in risks]

# --- GLOBAL SIMULATION LOGIC ---
if 'sim_active' not in st.session_state:
    st.session_state.sim_active = False

if st.session_state.sim_active:
    sim_type = st.session_state.get('sim_type', '')
    target_id = st.session_state.get('sim_patient_id', 0)
    
    target_idx = latest_data[latest_data['patient_id'] == target_id].index[0]
    
    if sim_type == 'asthma':
        latest_data.at[target_idx, 'peak_flow'] = 110
        latest_data.at[target_idx, 'pm10'] = 200
        latest_data.at[target_idx, 'heart_rate'] = 140
        latest_data.at[target_idx, 'risk_level'] = 'Critical'
        
    elif sim_type == 'hyperglycemia':
        latest_data.at[target_idx, 'glucose'] = 450
        latest_data.at[target_idx, 'heart_rate'] = 130
        latest_data.at[target_idx, 'risk_level'] = 'Critical'

# --- UI HEADER ---
st.markdown('<div class="main-header">🏥 PediaCare Connect</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #7f8c8d; font-size: 1.2rem; margin-top: -15px; font-weight: 600;">Longitudinal Pediatric Monitoring Platform for Oman 🇴🇲</p>', unsafe_allow_html=True)

# --- SIDEBAR NAVIGATION & SIMULATION ---
st.sidebar.markdown("""
<div style="text-align: center; padding: 20px;">
    <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Flag_of_Oman.svg/320px-Flag_of_Oman.svg.png" width="120" style="border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.2);">
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### 🧭 Navigation")

view = st.sidebar.radio(
    "Select View:",
    ["🏥 Hospital Command Center", "👨‍👩‍👧 Family Portal", "🏫 School Dashboard", "💬 Alert Communication Hub"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

# --- SIMULATION CONTROLS ---
st.sidebar.markdown("### 🎮 Live Simulation")
st.sidebar.info("Trigger a critical event to see real-time alert flow between Hospital, Family, and School.")

col1, col2 = st.sidebar.columns(2)

with col1:
    if st.button("🌪️ Asthma\nCrisis", use_container_width=True, type="primary"):
        st.session_state.sim_active = True
        st.session_state.sim_type = 'asthma'
        st.session_state.sim_patient_id = 0
        st.session_state.sim_time = datetime.now()
        st.rerun()

with col2:
    if st.button("📈 High\nGlucose", use_container_width=True, type="primary"):
        st.session_state.sim_active = True
        st.session_state.sim_type = 'hyperglycemia'
        st.session_state.sim_patient_id = 0
        st.session_state.sim_time = datetime.now()
        st.rerun()

if st.sidebar.button("🔄 Reset", use_container_width=True):
    st.session_state.sim_active = False
    for key in ['sim_type', 'sim_patient_id', 'sim_time']:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Live Statistics")

total_patients = len(patient_profiles)
critical_count = sum(latest_data['risk_level'] == 'Critical')
moderate_count = sum(latest_data['risk_level'] == 'Moderate')
stable_count = sum(latest_data['risk_level'] == 'Stable')

st.sidebar.markdown(f"""
<div class="stat-box">
    <div class="stat-number">{total_patients}</div>
    <div class="stat-label">Active Patients</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(f"""
<div class="stat-box" style="margin-top: 12px;">
    <div class="stat-number" style="background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{critical_count}</div>
    <div class="stat-label">Critical</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(f"""
<div class="stat-box" style="margin-top: 12px;">
    <div class="stat-number" style="background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{moderate_count}</div>
    <div class="stat-label">Moderate</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(f"""
<div class="stat-box" style="margin-top: 12px;">
    <div class="stat-number" style="background: linear-gradient(135deg, #27ae60 0%, #229954 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{stable_count}</div>
    <div class="stat-label">Stable</div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# VIEW 1: HOSPITAL COMMAND CENTER
# ==========================================

if view == "🏥 Hospital Command Center":
    
    # Show Alert Banner if simulation active
    if st.session_state.sim_active:
        sim_type = st.session_state.sim_type
        
        if sim_type == 'asthma':
            alert_msg = "Acute Asthma Exacerbation - Peak Flow Critical!"
            alert_icon = "🌪️"
        elif sim_type == 'hyperglycemia':
            alert_msg = "Severe Hyperglycemia - Risk of DKA!"
            alert_icon = "📈"
        else:
            alert_msg = "Critical Alert Detected"
            alert_icon = "🚨"
        
        st.markdown(f"""
        <div class="alert-banner">
            <div class="alert-icon">{alert_icon}</div>
            <div>
                <div style="font-size: 1.5rem; margin-bottom: 8px;">CRITICAL ALERT: {alert_msg}</div>
                <div style="font-size: 1rem; font-weight: 400; opacity: 0.95;">
                    Patient: Layla | Timestamp: {datetime.now().strftime('%H:%M:%S')} | Source: IoT Sensors + AI Analysis
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🎯 Live Patient Triage</div>', unsafe_allow_html=True)

    # Render Patient Grid
    cols = st.columns(3) 
    for i, row in latest_data.iterrows():
        col_idx = i % 3
        with cols[col_idx]:
            is_sim_target = (st.session_state.get('sim_patient_id') == row['patient_id'] and 
                           st.session_state.sim_active)
            
            status_class = ("status-stable" if row['risk_level'] == 'Stable' 
                          else ("status-moderate" if row['risk_level'] == 'Moderate' 
                                else "status-critical"))
            
            badge_class = ("badge-success" if row['risk_level'] == 'Stable' 
                         else ("badge-warning" if row['risk_level'] == 'Moderate' 
                               else "badge-critical"))
            
            anim_class = "pulse-active" if (row['risk_level'] == 'Critical' and is_sim_target) else ""

            st.markdown(f"""
            <div class="patient-card {status_class} {anim_class}">
                <h3 style="margin: 0 0 12px 0; color: #2c3e50; font-weight: 800;">
                    👤 {row['name']}
                </h3>
                <p style="margin: 5px 0; color: #7f8c8d; font-size: 0.95rem; font-weight: 500;">
                    <strong>Age:</strong> {row['age']} years | <strong>Condition:</strong> {row['condition']}
                </p>
                <div style="margin: 12px 0;">
                    <span class="{badge_class} badge">{row['risk_level']}</span>
                </div>
                <hr style="margin: 15px 0; border: none; border-top: 2px solid #ecf0f1;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px;">
                    <div style="background: rgba(102, 126, 234, 0.05); padding: 10px; border-radius: 8px;">
                        <p style="margin: 0; font-size: 0.75rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: 0.5px;">Glucose</p>
                        <p style="margin: 5px 0 0 0; font-size: 1.3rem; font-weight: 700; color: #667eea;">{int(row['glucose'])}</p>
                        <p style="margin: 0; font-size: 0.7rem; color: #95a5a6;">mg/dL</p>
                    </div>
                    <div style="background: rgba(240, 147, 251, 0.05); padding: 10px; border-radius: 8px;">
                        <p style="margin: 0; font-size: 0.75rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: 0.5px;">Peak Flow</p>
                        <p style="margin: 5px 0 0 0; font-size: 1.3rem; font-weight: 700; color: #f093fb;">{int(row['peak_flow'])}</p>
                        <p style="margin: 0; font-size: 0.7rem; color: #95a5a6;">L/min</p>
                    </div>
                    <div style="background: rgba(243, 156, 18, 0.05); padding: 10px; border-radius: 8px;">
                        <p style="margin: 0; font-size: 0.75rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: 0.5px;">Heart Rate</p>
                        <p style="margin: 5px 0 0 0; font-size: 1.3rem; font-weight: 700; color: #f39c12;">{int(row['heart_rate'])}</p>
                        <p style="margin: 0; font-size: 0.7rem; color: #95a5a6;">bpm</p>
                    </div>
                    <div style="background: rgba(231, 76, 60, 0.05); padding: 10px; border-radius: 8px;">
                        <p style="margin: 0; font-size: 0.75rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: 0.5px;">Temperature</p>
                        <p style="margin: 5px 0 0 0; font-size: 1.3rem; font-weight: 700; color: #e74c3c;">{int(row['temperature'])}</p>
                        <p style="margin: 0; font-size: 0.7rem; color: #95a5a6;">°C</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # --- DEEP DIVE ANALYTICS ---
    st.markdown('<div class="section-header">🔬 Deep Analysis & AI Correlation Engine</div>', unsafe_allow_html=True)
    
    patient_options = latest_data['name'].tolist()
    
    # Auto-select simulated patient if active
    default_idx = 0
    if st.session_state.sim_active:
        sim_pid = st.session_state.sim_patient_id
        default_idx = int(latest_data[latest_data['patient_id'] == sim_pid].index[0])

    selected_patient_name = st.selectbox(
        "🔍 Select Patient for Detailed Analysis", 
        patient_options, 
        index=default_idx, 
        key="hospital_patient_select"
    )
    
    patient_id = latest_data[latest_data['name'] == selected_patient_name]['patient_id'].values[0]
    p_data = df_cohort[df_cohort['patient_id'] == patient_id]
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.markdown("**📈 Multivariate Correlation: Clinical Vitals vs Environmental Factors**")
        
        fig = go.Figure()
        
        # Vitals with enhanced styling
        fig.add_trace(go.Scatter(
            x=p_data['timestamp'], 
            y=p_data['glucose'], 
            name='Glucose', 
            yaxis='y', 
            line=dict(color='#667eea', width=3),
            mode='lines+markers',
            marker=dict(size=6, line=dict(width=2, color='white'))
        ))
        
        fig.add_trace(go.Scatter(
            x=p_data['timestamp'], 
            y=p_data['peak_flow'], 
            name='Peak Flow', 
            yaxis='y2', 
            line=dict(color='#f093fb', width=2, dash='dot'),
            mode='lines'
        ))
        
        fig.add_trace(go.Scatter(
            x=p_data['timestamp'], 
            y=p_data['pm10'], 
            name='PM10 (Pollution)', 
            yaxis='y3', 
            line=dict(color='#f39c12', width=2),
            fill='tozeroy',
            fillcolor='rgba(243, 156, 18, 0.15)'
        ))
        
        # Highlight Events
        dust_data = p_data[p_data['event'] == 'Dust Storm (Shamal)']
        if not dust_data.empty:
            fig.add_vrect(
                x0=dust_data['timestamp'].min(), 
                x1=dust_data['timestamp'].max(), 
                annotation_text="🌪️ Dust Storm", 
                annotation_position="top left",
                annotation=dict(font=dict(size=14, color='#f39c12', family='Inter')),
                fillcolor="orange", 
                opacity=0.15, 
                layer="below", 
                line_width=0
            )
        
        heat_data = p_data[p_data['event'] == 'Heatwave']
        if not heat_data.empty:
            fig.add_vrect(
                x0=heat_data['timestamp'].min(), 
                x1=heat_data['timestamp'].max(), 
                annotation_text="🌡️ Heatwave", 
                annotation_position="top left",
                annotation=dict(font=dict(size=14, color='#e74c3c', family='Inter')),
                fillcolor="red", 
                opacity=0.1, 
                layer="below", 
                line_width=0
            )
        
        fig.update_layout(
            xaxis=dict(
                title="Timeline", 
                showgrid=True, 
                gridcolor='rgba(0,0,0,0.05)',
                title_font=dict(size=14, family='Inter', color='#2c3e50')
            ),
            yaxis=dict(
                title="Glucose (mg/dL)", 
                side="left", 
                showgrid=True,
                gridcolor='rgba(102, 126, 234, 0.1)',
                title_font=dict(size=14, family='Inter', color='#667eea')
            ),
            yaxis2=dict(
                title="Peak Flow (L/min)", 
                overlaying="y", 
                side="right", 
                showgrid=False,
                title_font=dict(size=14, family='Inter', color='#f093fb')
            ),
            yaxis3=dict(
                title="Pollution (PM10)", 
                overlaying="y", 
                side="right", 
                position=0.95, 
                showgrid=False,
                title_font=dict(size=14, family='Inter', color='#f39c12')
            ),
            legend=dict(
                orientation="h", 
                y=1.15, 
                x=0,
                font=dict(family='Inter', size=12)
            ),
            height=500,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(255,255,255,0.95)',
            hovermode='x unified',
            font=dict(family='Inter')
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        <div class="info-box">
            <h4>💡 AI Insight (XAI Explainability)</h4>
            <p style="margin-bottom: 0; line-height: 1.8;">
                Notice how the <strong>orange pollution curve (PM10)</strong> spikes dramatically during the 
                "Dust Storm" event, and simultaneously the <strong>pink peak flow curve</strong> drops 
                significantly. This is the <strong>causal correlation</strong> our AI model detects in real-time 
                to predict asthma crisis risk and trigger preventive alerts.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("**🧠 XAI Risk Explainer**")
        st.markdown("*Why is this patient at risk?*")
        
        current_patient_row = latest_data[latest_data['patient_id'] == patient_id].iloc[0]
        current_snapshot = current_patient_row[['glucose', 'peak_flow', 'pm10', 'temperature', 'heart_rate']].values.reshape(1, -1)
        
        base_val = 0.5
        shap_glucose = (current_snapshot[0][0] - 100) * 0.01
        shap_pm10 = (current_snapshot[0][2] - 50) * 0.02
        shap_pf = (200 - current_snapshot[0][1]) * 0.015
        shap_temp = (current_snapshot[0][3] - 30) * 0.008
        shap_hr = (current_snapshot[0][4] - 80) * 0.005
        
        shap_vals = [shap_glucose, shap_pf, shap_pm10, shap_temp, shap_hr]
        
        fig_xai = go.Figure(go.Waterfall(
            orientation="h", 
            measure=["relative"]*5 + ["total"],
            x=shap_vals + [sum(shap_vals) + base_val],
            text=[f"{v:.3f}" for v in shap_vals] + [f"{sum(shap_vals) + base_val:.2f}"],
            y=["Glucose", "Peak Flow", "Pollution", "Temperature", "Heart Rate", "Total Risk"],
            base=base_val, 
            decreasing={"marker": {"color": "#27ae60", "line": {"width": 2, "color": "#229954"}}}, 
            increasing={"marker": {"color": "#e74c3c", "line": {"width": 2, "color": "#c0392b"}}}, 
            totals={"marker": {"color": "#667eea", "line": {"width": 2, "color": "#764ba2"}}}
        ))
        
        fig_xai.update_layout(
            title=dict(
                text="Feature Contribution to Risk Score",
                font=dict(size=16, family='Inter', color='#2c3e50')
            ),
            xaxis_title="Risk Contribution",
            height=450,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(255,255,255,0.95)',
            font=dict(family='Inter'),
            xaxis=dict(title_font=dict(size=12, family='Inter')),
            yaxis=dict(title_font=dict(size=12, family='Inter'))
        )
        
        st.plotly_chart(fig_xai, use_container_width=True)
        
        # Current metrics
        st.markdown("**📋 Current Snapshot**")
        
        metrics_data = [
            ("Glucose", int(current_patient_row['glucose']), "mg/dL", "#667eea"),
            ("Peak Flow", int(current_patient_row['peak_flow']), "L/min", "#f093fb"),
            ("PM10", int(current_patient_row['pm10']), "μg/m³", "#f39c12"),
        ]
        
        for label, value, unit, color in metrics_data:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, white 0%, {color}15 100%); 
                        padding: 12px; border-radius: 10px; margin: 8px 0;
                        border-left: 4px solid {color};">
                <div style="font-size: 0.75rem; color: #7f8c8d; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px;">{label}</div>
                <div style="font-size: 1.8rem; font-weight: 800; color: {color};">{value} <span style="font-size: 0.9rem; font-weight: 400; color: #95a5a6;">{unit}</span></div>
            </div>
            """, unsafe_allow_html=True)

# ==========================================
# VIEW 2: FAMILY PORTAL
# ==========================================
elif view == "👨‍👩‍👧 Family Portal":
    
    st.markdown('<div class="section-header">👨‍👩‍👧 Your Child\'s Health Dashboard</div>', unsafe_allow_html=True)
    
    child_name = st.selectbox(
        "Select Your Child", 
        [p['name'] for p in patient_profiles], 
        key="family_child_select"
    )
    
    child_data = df_cohort[df_cohort['name'] == child_name]
    last_row = latest_data[latest_data['name'] == child_name].iloc[0]
    child_profile = [p for p in patient_profiles if p['name'] == child_name][0]
    
    # Check if simulation affects this child
    is_sim_target = (st.session_state.get('sim_patient_id') == child_profile['id'] and 
                    st.session_state.sim_active)
    
    if is_sim_target:
        st.markdown("""
        <div class="alert-banner">
            <div class="alert-icon">🚨</div>
            <div>
                <div style="font-size: 1.5rem;">URGENT ALERT FROM HOSPITAL</div>
                <div style="font-size: 1rem; font-weight: 400; opacity: 0.95;">
                    Please check your child's vitals immediately and respond via the Alert Hub
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Dashboard cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: left;">
            <h2 style="margin: 0; color: #667eea; font-weight: 800; font-size: 2rem;">👤 {child_name}</h2>
            <p style="color: #7f8c8d; margin: 12px 0 0 0; font-size: 1.1rem; font-weight: 500;">
                Age: {child_profile['age']} years<br>
                Condition: {child_profile['condition']}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        glucose_status = "Normal" if 70 <= last_row['glucose'] <= 180 else "CRITICAL"
        glucose_color = "#27ae60" if glucose_status == "Normal" else "#e74c3c"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="background: linear-gradient(135deg, {glucose_color} 0%, {glucose_color}DD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                {int(last_row['glucose'])}
            </div>
            <div class="metric-label">Glucose (mg/dL)</div>
            <div style="margin-top: 10px;">
                <span class="badge badge-{'success' if glucose_status == 'Normal' else 'critical'}">{glucose_status}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        pf_status = "Normal" if last_row['peak_flow'] >= 200 else "CRITICAL"
        pf_color = "#27ae60" if pf_status == "Normal" else "#e74c3c"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="background: linear-gradient(135deg, {pf_color} 0%, {pf_color}DD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                {int(last_row['peak_flow'])}
            </div>
            <div class="metric-label">Peak Flow (L/min)</div>
            <div style="margin-top: 10px;">
                <span class="badge badge-{'success' if pf_status == 'Normal' else 'critical'}">{pf_status}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Alert section
    st.markdown('<div class="section-header">🚨 Alerts & Recommendations</div>', unsafe_allow_html=True)
    
    if last_row['event'] == "Dust Storm (Shamal)" and 'Asthma' in last_row['condition']:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); 
                    color: white; padding: 24px; border-radius: 16px; margin-bottom: 20px;
                    box-shadow: 0 8px 24px rgba(231, 76, 60, 0.3);">
            <h3 style="margin: 0 0 15px 0; font-weight: 800; font-size: 1.5rem;">🚨 URGENT ALERT: Dust Storm Detected</h3>
            <p style="margin: 8px 0; font-size: 1.1rem; line-height: 1.8;"><strong>Action Required:</strong> Keep {child_name} indoors immediately. Close all windows.</p>
            <p style="margin: 8px 0; font-size: 1rem; line-height: 1.8;"><strong>AI Analysis:</strong> High PM10 levels ({int(last_row['pm10'])} μg/m³) detected. Asthma risk elevated by 85%. Ensure rescue inhaler is accessible.</p>
            <p style="margin: 8px 0; font-size: 1rem;"><strong>School Status:</strong> Outdoor activities cancelled automatically.</p>
        </div>
        """, unsafe_allow_html=True)
    elif last_row['glucose'] > 200:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%); 
                    color: white; padding: 24px; border-radius: 16px; margin-bottom: 20px;
                    box-shadow: 0 8px 24px rgba(243, 156, 18, 0.3);">
            <h3 style="margin: 0 0 15px 0; font-weight: 800; font-size: 1.5rem;">⚠️ High Glucose Alert</h3>
            <p style="margin: 8px 0; font-size: 1.1rem;"><strong>Current Level:</strong> {int(last_row['glucose'])} mg/dL (Target: 70-180)</p>
            <p style="margin: 8px 0; font-size: 1rem;"><strong>AI Recommendation:</strong> Check ketones. Consider correction dose based on your protocol.</p>
            <p style="margin: 8px 0; font-size: 1rem;"><strong>Possible Cause:</strong> Heat stress detected (Temp: {int(last_row['temperature'])}°C). Increase hydration.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #27ae60 0%, #229954 100%); 
                    color: white; padding: 24px; border-radius: 16px; margin-bottom: 20px;
                    box-shadow: 0 8px 24px rgba(39, 174, 96, 0.3);">
            <h3 style="margin: 0 0 15px 0; font-weight: 800; font-size: 1.5rem;">✅ All Systems Normal</h3>
            <p style="margin: 8px 0; font-size: 1.1rem;">{child_name}'s vital signs are within healthy ranges.</p>
            <p style="margin: 8px 0; font-size: 1rem;"><strong>Environment:</strong> No adverse weather conditions detected.</p>
            <p style="margin: 8px 0; font-size: 1rem;"><strong>Next Check:</strong> Continue regular monitoring schedule.</p>
        </div>
        """, unsafe_allow_html=True)

    # Chart
    st.markdown('<div class="section-header">📊 7-Day Health Trend</div>', unsafe_allow_html=True)
    
    fig_fam = go.Figure()
    
    fig_fam.add_trace(go.Scatter(
        x=child_data['timestamp'], 
        y=child_data['glucose'], 
        name='Glucose',
        line=dict(color='#667eea', width=3),
        mode='lines+markers',
        marker=dict(size=6, line=dict(width=2, color='white'))
    ))
    
    fig_fam.add_trace(go.Scatter(
        x=child_data['timestamp'], 
        y=child_data['peak_flow'], 
        name='Peak Flow',
        line=dict(color='#f093fb', width=3),
        mode='lines+markers',
        marker=dict(size=6, line=dict(width=2, color='white')),
        yaxis='y2'
    ))
    
    # Reference lines
    fig_fam.add_hline(
        y=180, 
        line_dash="dash", 
        line_color="#e74c3c", 
        line_width=2,
        annotation_text="High Glucose Threshold", 
        annotation_position="right",
        annotation=dict(font=dict(size=12, color='#e74c3c', family='Inter'))
    )
    
    fig_fam.add_hline(
        y=70, 
        line_dash="dash", 
        line_color="#f39c12", 
        line_width=2,
        annotation_text="Low Glucose Threshold", 
        annotation_position="right",
        annotation=dict(font=dict(size=12, color='#f39c12', family='Inter'))
    )
    
    fig_fam.update_layout(
        title=dict(
            text=f"{child_name}'s Weekly Trend",
            font=dict(size=18, family='Inter', color='#2c3e50', weight=700)
        ),
        xaxis_title="Date & Time",
        yaxis_title="Glucose (mg/dL)",
        yaxis=dict(title_font=dict(color='#667eea', size=14, family='Inter')),
        yaxis2=dict(
            title="Peak Flow (L/min)", 
            overlaying="y", 
            side="right",
            title_font=dict(color='#f093fb', size=14, family='Inter')
        ),
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(255,255,255,0.95)',
        hovermode='x unified',
        legend=dict(
            orientation="h",
            y=1.15,
            font=dict(family='Inter', size=12)
        ),
        font=dict(family='Inter')
    )
    
    st.plotly_chart(fig_fam, use_container_width=True)
    
    # Quick Actions
    st.markdown('<div class="section-header">⚡ Quick Actions</div>', unsafe_allow_html=True)
    
    act_col1, act_col2, act_col3 = st.columns(3)
    
    with act_col1:
        if st.button("📞 Contact Hospital", use_container_width=True, type="primary"):
            st.success("✅ Message sent to hospital team. They will respond within 15 minutes.")
            st.balloons()
    
    with act_col2:
        if st.button("📝 Log Meal/Activity", use_container_width=True):
            st.info("📋 Meal logging interface opened")
    
    with act_col3:
        if st.button("📥 Download Report", use_container_width=True):
            st.success("📄 Weekly health report generated and ready for download")

# ==========================================
# VIEW 3: SCHOOL DASHBOARD
# ==========================================
elif view == "🏫 School Dashboard":
    
    st.markdown('<div class="section-header">🏫 School Health & Environment Monitor</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Purpose</h4>
        <p style="margin-bottom: 0; line-height: 1.8;">
            This dashboard helps school nurses and teachers anticipate health issues based on 
            environmental conditions and coordinate with families & hospitals for student safety.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Current Environmental Status
    latest_env = df_cohort.iloc[-1]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        temp_status = "Normal" if latest_env['temperature'] < 35 else "Extreme Heat"
        temp_color = "#27ae60" if temp_status == "Normal" else "#e74c3c"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="background: linear-gradient(135deg, {temp_color} 0%, {temp_color}DD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                {int(latest_env['temperature'])}°C
            </div>
            <div class="metric-label">Current Temperature</div>
            <div style="margin-top: 10px;">
                <span class="badge badge-{'success' if temp_status == 'Normal' else 'critical'}">{temp_status}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        pm10_status = "Healthy" if latest_env['pm10'] < 50 else "Hazardous"
        pm10_color = "#27ae60" if pm10_status == "Healthy" else "#e74c3c"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="background: linear-gradient(135deg, {pm10_color} 0%, {pm10_color}DD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                {int(latest_env['pm10'])}
            </div>
            <div class="metric-label">Air Quality (PM10)</div>
            <div style="margin-top: 10px;">
                <span class="badge badge-{'success' if pm10_status == 'Healthy' else 'critical'}">{pm10_status}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        event_status = latest_env['event']
        event_color = "#27ae60" if event_status == "Normal" else "#e74c3c"
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 2rem; margin-bottom: 8px;">{
                "🌪️" if event_status == "Dust Storm (Shamal)" else 
                ("🌡️" if event_status == "Heatwave" else "☀️")
            }</div>
            <div class="metric-value" style="font-size: 1.8rem; background: linear-gradient(135deg, {event_color} 0%, {event_color}DD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                {event_status}
            </div>
            <div class="metric-label">Current Event</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Activity Recommendations
    st.markdown('<div class="section-header">🏃 Outdoor Activity Recommendations</div>', unsafe_allow_html=True)
    
    if latest_env['event'] == "Dust Storm (Shamal)":
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); 
                    color: white; padding: 24px; border-radius: 16px;
                    box-shadow: 0 8px 24px rgba(231, 76, 60, 0.3);">
            <h3 style="margin: 0 0 15px 0; font-weight: 800;">❌ CANCEL All Outdoor Activities</h3>
            <p style="margin: 8px 0; font-size: 1.1rem;"><strong>Reason:</strong> Dust storm in progress with PM10 levels at {int(latest_env['pm10'])} μg/m³</p>
            <p style="margin: 8px 0;"><strong>Action:</strong> Keep all students indoors. Close windows in classrooms.</p>
            <p style="margin: 8px 0;"><strong>At-Risk Students:</strong> 3 asthma patients on campus - nurses alerted automatically.</p>
        </div>
        """, unsafe_allow_html=True)
    elif latest_env['event'] == "Heatwave":
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%); 
                    color: white; padding: 24px; border-radius: 16px;
                    box-shadow: 0 8px 24px rgba(243, 156, 18, 0.3);">
            <h3 style="margin: 0 0 15px 0; font-weight: 800;">⚠️ MODIFY Outdoor Activities</h3>
            <p style="margin: 8px 0; font-size: 1.1rem;"><strong>Reason:</strong> Extreme heat ({int(latest_env['temperature'])}°C)</p>
            <p style="margin: 8px 0;"><strong>Action:</strong> Limit outdoor PE to 20 minutes. Provide frequent water breaks.</p>
            <p style="margin: 8px 0;"><strong>At-Risk Students:</strong> 2 diabetes patients require glucose monitoring.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #27ae60 0%, #229954 100%); 
                    color: white; padding: 24px; border-radius: 16px;
                    box-shadow: 0 8px 24px rgba(39, 174, 96, 0.3);">
            <h3 style="margin: 0 0 15px 0; font-weight: 800;">✅ Normal Conditions - All Activities Approved</h3>
            <p style="margin: 8px 0; font-size: 1.1rem;"><strong>Weather:</strong> Safe for outdoor activities</p>
            <p style="margin: 8px 0;"><strong>Air Quality:</strong> Healthy (PM10: {int(latest_env['pm10'])} μg/m³)</p>
        </div>
        """, unsafe_allow_html=True)
    
    # At-Risk Students
    st.markdown('<div class="section-header">👥 At-Risk Students on Campus</div>', unsafe_allow_html=True)
    
    at_risk_students = latest_data[latest_data['risk_level'] != 'Stable']
    
    if len(at_risk_students) > 0:
        for _, student in at_risk_students.iterrows():
            badge_class = "badge-critical" if student['risk_level'] == 'Critical' else "badge-warning"
            st.markdown(f"""
            <div class="message-school">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <strong style="font-size: 1.1rem;">{student['name']}</strong>
                    <span class="{badge_class} badge">{student['risk_level']}</span>
                </div>
                <p style="margin: 5px 0; color: #7f8c8d;">
                    {student['age']} years | {student['condition']}
                </p>
                <p style="margin: 8px 0 0 0; font-size: 0.95rem; color: #2c3e50;">
                    <strong>Latest:</strong> Glucose {int(student['glucose'])} mg/dL | Peak Flow {int(student['peak_flow'])} L/min
                </p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #27ae60 0%, #229954 100%); 
                    color: white; padding: 20px; border-radius: 12px; text-align: center;">
            <h4 style="margin: 0;">✅ No students currently at elevated risk</h4>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# VIEW 4: ALERT COMMUNICATION HUB
# ==========================================
elif view == "💬 Alert Communication Hub":
    
    st.markdown('<div class="section-header">💬 Collaborative Alert & Response System</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Real-Time Coordination</h4>
        <p style="margin-bottom: 0; line-height: 1.8;">
            This hub enables seamless communication between <strong>Hospital</strong>, <strong>Family</strong>, 
            and <strong>School</strong> during health alerts. All parties can view the conversation thread 
            and respond in real-time to coordinate care.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show new incoming alert if simulation is active
    if st.session_state.sim_active:
        sim_type = st.session_state.sim_type
        sim_time = st.session_state.get('sim_time', datetime.now())
        
        if sim_type == 'asthma':
            alert_msg = "Acute Asthma Exacerbation - Peak Flow critically low"
            alert_detail = "Patient: Layla | Peak Flow: 110 L/min (Normal: >200) | PM10: 200 μg/m³"
        else:
            alert_msg = "Severe Hyperglycemia - Risk of DKA"
            alert_detail = "Patient: Layla | Glucose: 450 mg/dL (Normal: 70-180)"
        
        st.markdown(f"""
        <div class="alert-banner">
            <div class="alert-icon">🚨</div>
            <div>
                <div style="font-size: 1.5rem; margin-bottom: 8px;">NEW CRITICAL ALERT: {alert_msg}</div>
                <div style="font-size: 1rem; font-weight: 400; opacity: 0.95;">
                    {alert_detail}<br>
                    Timestamp: {sim_time.strftime('%Y-%m-%d %H:%M:%S')} | Source: AI Analysis + IoT Sensors
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Alert thread summary
    st.markdown('<div class="section-header">📊 Alert Overview</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    patient_alerts = alert_thread[alert_thread['patient'] == "Layla"]
    duration = (patient_alerts['timestamp'].max() - patient_alerts['timestamp'].min()).total_seconds() / 3600
    status = patient_alerts.iloc[-1]['status']
    status_text = "Resolved" if status == "success" else "Active"
    status_color = "#27ae60" if status == "success" else "#e74c3c"
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(patient_alerts)}</div>
            <div class="metric-label">Total Messages</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{duration:.1f}h</div>
            <div class="metric-label">Alert Duration</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="background: linear-gradient(135deg, {status_color} 0%, {status_color}DD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.8rem;">
                {status_text}
            </div>
            <div class="metric-label">Alert Status</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">25 min</div>
            <div class="metric-label">Avg Response</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Message Thread
    st.markdown('<div class="section-header">💬 Conversation Thread</div>', unsafe_allow_html=True)
    
    for _, msg in patient_alerts.iterrows():
        sender_class = f"message-{msg['sender'].lower()}"
        time_str = msg['timestamp'].strftime('%H:%M')
        date_str = msg['timestamp'].strftime('%Y-%m-%d')
        
        # Icon based on sender
        if msg['sender'] == "Hospital":
            icon = "🏥"
            sender_color = "#2196f3"
        elif msg['sender'] == "Family":
            icon = "👨‍👩‍👧"
            sender_color = "#9c27b0"
        else:
            icon = "🏫"
            sender_color = "#ff9800"
        
        st.markdown(f"""
        <div class="message-bubble {sender_class}">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.5rem;">{icon}</span>
                    <strong style="font-size: 1.1rem; color: {sender_color};">{msg['sender']}</strong>
                </div>
                <span style="color: #95a5a6; font-size: 0.85rem; font-weight: 500;">
                    {date_str} at {time_str}
                </span>
            </div>
            <p style="margin: 0; line-height: 1.7; color: #2c3e50; font-size: 1.05rem;">
                {msg['message']}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # New Message Interface
    st.markdown('<div class="section-header">✍️ Send New Message</div>', unsafe_allow_html=True)
    
    msg_col1, msg_col2 = st.columns([3, 1])
    
    with msg_col1:
        new_message = st.text_area(
            "Type your message...", 
            height=120, 
            key="new_message_input",
            placeholder="Enter your message here..."
        )
    
    with msg_col2:
        sender_role = st.selectbox(
            "Sending as:", 
            ["Hospital", "Family", "School"], 
            key="sender_role_select"
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("📤 Send Message", use_container_width=True, type="primary"):
            if new_message:
                st.success(f"✅ Message sent as {sender_role}")
                st.balloons()
            else:
                st.warning("⚠️ Please enter a message")
    
    # AI Insights
    st.markdown('<div class="section-header">🤖 AI-Generated Insights & Predictions</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
                border-left: 5px solid #667eea;
                padding: 24px;
                border-radius: 12px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.05);">
        <h4 style="margin-top: 0; color: #667eea; font-weight: 800; font-size: 1.3rem;">💡 AI Analysis of Current Alert</h4>
        
        <div style="margin: 15px 0;">
            <p style="margin: 8px 0;"><strong>Root Cause Identified:</strong> Heat stress (38°C) + physical activity (40 min PE) → glucose spike</p>
            <p style="margin: 8px 0;"><strong>Correlation Confidence:</strong> <span style="color: #27ae60; font-weight: 700;">92%</span></p>
            <p style="margin: 8px 0;"><strong>Predicted Timeline:</strong> Glucose stabilization expected within 2 hours with current intervention</p>
        </div>
        
        <h5 style="margin-top: 20px; margin-bottom: 10px; color: #2c3e50; font-weight: 700;">Suggested Actions:</h5>
        <ul style="margin: 0; padding-left: 20px; line-height: 2;">
            <li>✅ Correction dose administered (completed)</li>
            <li>✅ Hydration increased (completed)</li>
            <li>⏳ Monitor glucose at 18:00 (pending)</li>
            <li>📋 Update school: avoid outdoor PE during heat alerts</li>
        </ul>
        
        <p style="margin-top: 20px; padding-top: 15px; border-top: 1px solid rgba(102, 126, 234, 0.2);">
            <strong>Similar Cases:</strong> 5 similar incidents in database - all resolved within 3 hours using this protocol
        </p>
    </div>
    """, unsafe_allow_html=True)

# --- FOOTER ---
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; padding: 30px; background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(118, 75, 162, 0.05) 100%); 
            border-radius: 12px; margin-top: 40px;">
    <p style="margin: 0; color: #2c3e50; font-weight: 700; font-size: 1.1rem;">
        <strong>PediaCare Connect</strong> | Powered by AI & XAI
    </p>
    <p style="margin: 10px 0 0 0; color: #7f8c8d; font-size: 0.95rem;">
        🇴🇲 Developed for Oman Healthcare System | <strong>Orbinsys</strong> © 2026
    </p>
</div>
""", unsafe_allow_html=True)
