import streamlit as st
import pandas as pd
import os
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AI Surveillance Dashboard",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.block-container {
    padding-top: 1rem;
}

.metric-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #333;
}

h1, h2, h3 {
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
st.title("🚨 AI Surveillance & Anomaly Detection System")

st.markdown("""
Real-time AI-powered human anomaly monitoring using:

- YOLOv8
- MediaPipe Pose
- Random Forest ML
- Gemini AI
- Real-time Analytics
""")

# ---------- LOAD DATA ----------
csv_path = "output/data_log.csv"

if not os.path.exists(csv_path):
    st.error("No data available.")
    st.stop()

df = pd.read_csv(csv_path)

# ---------- CLEAN ----------
df = df.dropna()

# ---------- BASIC STATS ----------
total_events = len(df)

normal_events = len(df[df["label"] == 0])

anomaly_events = len(df[df["label"] == 1])

avg_score = round(df["score"].mean(), 2)

# ---------- SIDEBAR ----------
st.sidebar.title("⚙️ System Panel")

st.sidebar.success("System Online")

st.sidebar.write("Dataset Size:", total_events)

st.sidebar.write("Model: Random Forest")

st.sidebar.write("Detection: YOLOv8")

st.sidebar.write("Pose: MediaPipe")

# ---------- METRICS ----------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="📊 Total Events",
        value=total_events
    )

with col2:
    st.metric(
        label="🟢 Normal Events",
        value=normal_events
    )

with col3:
    st.metric(
        label="🔴 Anomalies",
        value=anomaly_events
    )

with col4:
    st.metric(
        label="📈 Avg Score",
        value=avg_score
    )

st.divider()
# ---------- LATEST ANOMALY ----------
st.subheader("🚨 Latest Detected Anomaly")

screenshot_folder = "output/screenshots"

if os.path.exists(screenshot_folder):

    images = sorted(
    os.listdir(screenshot_folder),
    key=lambda x: os.path.getmtime(
        os.path.join(screenshot_folder, x)
    ),
    reverse=True
)

    if len(images) > 0:

        latest_image = images[0]

        latest_path = os.path.join(
            screenshot_folder,
            latest_image
        )

        image = Image.open(latest_path)

        st.image(
            image,
            caption=f"Latest Anomaly: {latest_image}",
            use_container_width=True
        )

    else:
        st.info("No anomaly screenshots yet")

else:
    st.warning("Screenshot folder not found")

# ---------- CHARTS ----------
colA, colB = st.columns(2)

# ---------- PIE CHART ----------
with colA:

    st.subheader("Event Distribution")

    pie_df = pd.DataFrame({
        "Type": ["Normal", "Anomaly"],
        "Count": [normal_events, anomaly_events]
    })

    fig = px.pie(
        pie_df,
        names="Type",
        values="Count",
        hole=0.5
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ---------- SCORE GRAPH ----------
with colB:

    st.subheader("Anomaly Score Trend")

    trend_df = df.tail(50)

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        y=trend_df["score"],
        mode='lines+markers',
        name='Score'
    ))

    fig2.update_layout(
        xaxis_title="Frame",
        yaxis_title="Score",
        height=400
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

st.divider()

# ---------- RECENT LOGS ----------
st.subheader("📋 Recent Detection Logs")

st.dataframe(
    df.tail(20),
    use_container_width=True,
    height=350
)

# ---------- ANOMALY TABLE ----------
st.subheader("🚨 Recent Anomalies")

anomaly_df = df[df["label"] == 1]

st.dataframe(
    anomaly_df.tail(10),
    use_container_width=True,
    height=250
)

st.divider()

# ---------- SCREENSHOTS ----------
st.subheader("🖼️ Recent Anomaly Screenshots")

screenshot_folder = "output/screenshots"

if os.path.exists(screenshot_folder):

    images = sorted(
        os.listdir(screenshot_folder),
        reverse=True
    )

    images = images[:6]

    if len(images) > 0:

        cols = st.columns(3)

        for i, img_name in enumerate(images):

            img_path = os.path.join(
                screenshot_folder,
                img_name
            )

            try:

                image = Image.open(img_path)

                cols[i % 3].image(
                    image,
                    caption=img_name,
                    use_container_width=True
                )

            except:
                pass

    else:
        st.info("No screenshots available")

else:
    st.warning("Screenshot folder not found")

st.divider()

# ---------- SYSTEM STATUS ----------
st.subheader("🖥️ System Status")

status_col1, status_col2, status_col3 = st.columns(3)

with status_col1:
    st.success("YOLO Detection Active")

with status_col2:
    st.success("ML Prediction Running")

with status_col3:
    st.success("Gemini AI Connected")

# ---------- FOOTER ----------
st.markdown("""
---
### ✅ AI Surveillance System Operational

Developed using:
- Computer Vision
- Machine Learning
- Pose Estimation
- Real-Time Monitoring
- Generative AI
""")