# app.py - FocusForge v5.1: Final Production Grade Dashboard
# Built for sustained deep work, intelligent recovery, and lifelong cognitive mastery.

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from inference.predictor import StudySensePredictor
from inference.flow_planner import generate_timetable, WEEKDAYS
from datetime import datetime, time
import os

# ========================================
# Page Config & Premium Styling
# ========================================
st.set_page_config(page_title="FocusForge", layout="wide", page_icon="🧗")

st.markdown("""
    <style>
    /* Main Background */
    .main { background-color: #f8fbff; }

    /* Fix for Metrics visibility */
    [data-testid="stMetricValue"] {
        color: #1e3a8a !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        padding: 15px !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    }

    /* Fix for Timetable Card visibility */
    .session-card { 
        padding: 12px; 
        border-radius: 8px; 
        margin-bottom: 8px; 
        border-left: 5px solid; 
        color: #0f172a !important; /* Force Dark Charcoal text */
        font-weight: 500;
    }
    
    h1, h2, h3, h4 { color: #1e3a8a; font-weight: 700; }
    </style>
""", unsafe_allow_html=True)

st.title("🧗 FocusForge")
st.markdown("### AI-Powered Cognitive Flow Engine")

# ========================================
# Initialization
# ========================================
@st.cache_resource
def load_engine():
    return StudySensePredictor()

predictor = load_engine()

# ========================================
# Sidebar: Shared User State
# ========================================
st.sidebar.header("🔧 Your Current Profile")
tab_phys, tab_env, tab_hist = st.sidebar.tabs(["💤 Physical", "🧠 Env", "📊 History"])

with tab_phys:
    sleep_hours = st.slider("Sleep last night (hours)", 4.0, 11.0, 7.5, 0.5)
    mood_before = st.slider("Current mood (1=low, 5=great)", 1, 5, 4)

with tab_env:
    distraction_level = st.slider("Expected distractions", 1, 5, 2)
    duration_min = st.slider("Session length (minutes)", 30, 180, 90, 15)
    subject_difficulty = st.slider("Average difficulty", 1, 5, 3)

with tab_hist:
    previous_day_study_h = st.slider("Study hours yesterday", 0.0, 12.0, 5.0, 0.5)
    prod_rolling_mean = st.slider("Recent productivity avg", 30.0, 100.0, 75.0, 1.0)
    prod_trend = st.slider("Performance trend", -20.0, 20.0, 0.0, 1.0)

st.sidebar.markdown("---")
risk_tolerance = st.sidebar.select_slider(
    "Risk tolerance (conservative ↔ aggressive)",
    options=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    value=0.3
)

user_state = {
    "sleep_hours": sleep_hours, "mood_before": mood_before,
    "distraction_level": distraction_level, "duration_min": duration_min,
    "subject_difficulty": subject_difficulty, "previous_day_study_h": previous_day_study_h,
    "prod_rolling_mean": prod_rolling_mean, "prod_trend": prod_trend,
    "risk_tolerance": risk_tolerance
}

# ========================================
# Main Tabs
# ========================================
tab_today, tab_planner = st.tabs(["📊 Today's Forecast", "🗓 Weekly Flow Planner"])

# ========================================
# TAB 1: TODAY – Instant Recommendation
# ========================================
with tab_today:
    st.header("📊 Optimal Focus Window Today")

    hours = range(6, 24)
    results = [predictor.predict(user_state, h) for h in hours]
    df = pd.DataFrame(results)

    # GUARD: Empty or Corrupt Prediction Handling
    if df.empty or df['productivity'].isna().all():
        st.error("🚨 **Engine Calibration Error**: The predictor returned insufficient data.")
        st.info("Check your 'History' inputs in the sidebar—extreme values may be causing model variance.")
        st.stop()

    best_row = df.loc[df['productivity'].idxmax()]
    best_hour = int(best_row['hour'])

    if df['burnout_risk'].min() > risk_tolerance:
        st.warning("🌙 **Full Recovery Day Recommended**")
        st.info("All time windows show elevated burnout risk relative to your tolerance. Focus on recharge today.")
    else:
        col_card, col_plot = st.columns([1, 2])

        with col_card:
            risk_color = "#27ae60" if best_row['burnout_risk'] < risk_tolerance else "#f39c12"
            st.markdown(f"""
                <div class="status-box" style="border-color: {risk_color};">
                    <h4 style="margin:0; color:#4b5563;">Peak Flow Window</h4>
                    <h1 style="margin:10px 0; color:#1e40af; font-size:4rem;">{best_hour}:00</h1>
                    <p style="margin:5px 0; font-size:1.2rem;">Predicted Focus: <b>{int(best_row['productivity'])}/100</b></p>
                    <p style="margin:5px 0; font-size:1.1rem;">Burnout Risk: <b>{best_row['burnout_risk']*100:.1f}%</b></p>
                </div>
            """, unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=best_row['burnout_risk'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]}, title={'text': "Burnout Risk %"},
                gauge={'axis': {'range': [0, 100]}, 'threshold': {'line': {'color': "red", 'width': 5}, 'value': risk_tolerance * 100}}
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_plot:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df['hour'], df['productivity'], marker='o', linewidth=3, label='Focus Potential', color='#2563eb', zorder=3)
            
            # Semantic Zone Mapping
            ax.axhspan(0, risk_tolerance * 100 * 0.7, color='green', alpha=0.1, label='Safe Zone')
            ax.axhspan(risk_tolerance * 100 * 0.7, risk_tolerance * 100, color='yellow', alpha=0.1, label='Caution')
            ax.axhspan(risk_tolerance * 100, 105, color='red', alpha=0.1, label='High Risk')
            
            ax.set_ylim(0, 105)
            ax.set_title("Cognitive Flow Forecast Today")
            ax.set_xlabel("Hour of Day")
            ax.legend(loc='upper right', fontsize='small')
            st.pyplot(fig)

# ========================================
# TAB 2: WEEKLY FLOW PLANNER
# ========================================
with tab_planner:
    st.header("🗓 Weekly Flow Timetable Generator")
    
    with st.expander("🛠 Global Rhythm & Preferences", expanded=True):
        col1, col2, col3 = st.columns(3)
        flow_mode = col1.selectbox("Weekly Intent", ["Balanced", "Sprint (push hard)", "Recovery (gentle)"])
        max_daily_h = col2.slider("Max Daily Focused Hours", 2, 10, 6)
        college_days = col3.multiselect("College/Fixed Days", WEEKDAYS, default=WEEKDAYS[:5])
        
        w_col, s_col = st.columns(2)
        wake_up_t = w_col.time_input("Wake-up Time", time(6, 0))
        sleep_t = s_col.time_input("Bedtime", time(23, 0))
        
        c_start_col, c_end_col = st.columns(2)
        college_start = c_start_col.time_input("Fixed Start", time(9, 0))
        college_end = c_end_col.time_input("Fixed End", time(16, 0))

    st.subheader("📖 Subjects & Cognitive Tasks")
    num_subjects = st.number_input("Number of subjects", 1, 8, 3)
    raw_subjects = []
    cols = st.columns(num_subjects if num_subjects <= 4 else 4)
    
    for i in range(num_subjects):
        with cols[i % 4]:
            s_name = st.text_input(f"Task {i+1} Name", f"Subject {i+1}", key=f"sn_{i}")
            s_type = st.selectbox("Type", ["deep", "light"], key=f"st_{i}")
            s_sess = st.number_input("Sessions/Wk", 1, 10, 4, key=f"ss_{i}")
            raw_subjects.append({'name': s_name, 'priority': 3, 'difficulty': 3, 'type': s_type, 'sessions_per_week': s_sess})

    if st.button("🧠 Forge Weekly Flow", type="primary"):
        # GUARD: Wake vs Sleep
        if wake_up_t >= sleep_t:
            st.error("🌙 **Invalid Rhythm**: Wake time must be earlier than sleep time for current logic.")
        # GUARD: Fixed commitment time logic
        elif college_end <= college_start:
            st.error("Fixed commitment end time must be after start time.")
        elif not raw_subjects:
            st.error("Please define at least one subject.")
        else:
            # GUARD: Handle Subject Name Duplication
            processed_subjects = []
            seen_names = {}
            for s in raw_subjects:
                name = s['name'].strip()
                seen_names[name] = seen_names.get(name, 0) + 1
                if seen_names[name] > 1: s['name'] = f"{name} ({seen_names[name]})"
                processed_subjects.append(s)

            college_schedule = {'days': college_days, 'start': college_start.strftime("%H:%M"), 'end': college_end.strftime("%H:%M")}
            preferences = {'wake_up': wake_up_t.strftime("%H:%M"), 'sleep_time': sleep_t.strftime("%H:%M"), 
                           'max_daily_hours': max_daily_h, 'flow_mode': flow_mode}

            with st.spinner("Analyzing energy patterns..."):
                timetable, explanations, metrics = generate_timetable(predictor, user_state, processed_subjects, college_schedule, preferences)

            st.success("🧗 Weekly Flow Forged!")

            # Metrics Summary
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Deep Work", f"{metrics['total_deep_hours']}h")
            m_col2.metric("Light Work", f"{metrics['total_light_hours']}h")
            m_col3.metric("Recovery", f"{metrics['total_rest_hours']}h")
            m_col4.metric("Avg Risk", f"{metrics['avg_burnout_risk']}%")
            
            if metrics['risk_weighted_day']:
                st.warning(f"💡 **Strategy Insight**: {metrics['risk_weighted_day']} has the highest intensity. Prepare for recovery after.")

            # Timetable Display
            for day in WEEKDAYS:
                with st.expander(f"📅 {day}", expanded=(day == "Monday")):
                    slots = timetable.get(day, [])
                    if not slots:
                        st.write("*Full Recovery Day - No sessions scheduled.*")
                    else:
                        for slot in slots:
                            color = "#d1fae5" if slot['type'] == 'rest' else ("#08921d" if slot['type'] == 'deep' else "#5d4eaa")
                            b_color = "#10b981" if slot['type'] == 'rest' else ("#3b82f6" if slot['type'] == 'deep' else "#6366f1")
                            st.markdown(f"""
                                <div class="session-card" style="background:{color}; border-color:{b_color};">
                                    <b>{slot['start']} - {slot['end']}</b> | {slot['subject']} 
                                    <small>({slot.get('type', 'study')})</small>
                                </div>
                            """, unsafe_allow_html=True)

            with st.expander("🔍 AI Reasoning & Alerts"):
                for exp in explanations:
                    st.write(f"- {exp}")

# ========================================
# Feedback Loop (Persistent)
# ========================================
st.markdown("### 📝 Help Evolve FocusForge")
f_score = st.slider("How did your last focus session feel? (1=drained, 5=deep flow)", 1, 5, 3)
f_comment = st.text_input("Optional notes (e.g., 'Coffee helped', 'Noisy dorm')")

if st.button("Submit Real-World Feedback"):
    os.makedirs("logs", exist_ok=True)
    feedback_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rating": f_score,
        "comment": f_comment,
        "sleep": user_state['sleep_hours'],
        "risk_tol": user_state['risk_tolerance']
    }
    log_path = "logs/feedback.csv"
    df_f = pd.DataFrame([feedback_data])
    df_f.to_csv(log_path, mode='a', header=not os.path.exists(log_path), index=False)
    st.success("Thank you! Your experience trains the next evolution of FocusForge.")

st.markdown("---")
st.caption("FocusForge • Built for sustained deep work and intelligent recovery • December 25, 2025")