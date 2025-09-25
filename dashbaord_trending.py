import streamlit as st
import pandas as pd
import sqlite3
import altair as alt
import os
import glob
from streamlit_autorefresh import st_autorefresh

# --- Config ---
session_id = "clip_4_3"
table_name = session_id
sqlite_dir = r"C:\Users\Oge\Desktop\project\data to label\storage\SQLite"
st.set_page_config(page_title=f"Dashboard_trend – {session_id}", layout="wide")
st.title(f"Trends & Analytics Dashboard – {session_id}")

# --- Auto-refresh every 2 seconds ---
st_autorefresh(interval=2000, key="datarefresh")

# --- Find latest DB file for this session ---
pattern = os.path.join(sqlite_dir, f"{session_id}*.db")
db_files = glob.glob(pattern)
if not db_files:
    st.error(f"No database files found for session '{session_id}'. Start the tracking script first.")
    st.stop()

# Pick the most recently modified DB
db_path = max(db_files, key=os.path.getmtime)
st.write(f"📂 Using database: {os.path.basename(db_path)}")

# --- Connect to SQLite ---
conn = sqlite3.connect(db_path, check_same_thread=False)

# --- Load session data ---
try:
    df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
except Exception as e:
    st.error(f"Error reading table '{table_name}': {e}")
    st.stop()

if df.empty:
    st.warning(f"No tracking data found in table '{table_name}'.")
    st.stop()

# --- Calculate detections and bags per frame ---
df['detections'] = df.groupby('video_time')['video_time'].transform('count')
df['bags_per_frame'] = df.groupby('video_time')['track_id'].transform('nunique')

# --- Calculate video seconds and time groupings ---
df['video_seconds'] = df['video_time'].apply(lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(':')))))
df['minute'] = (df['video_seconds'] // 60).astype(int)
df['five_minute'] = (df['minute'] // 5).astype(int)

# --- Calculate bags counted per 5-minute period (count events per period) ---
bags_counted_per_five_min = df[df['direction'].isin(['in', 'out'])].groupby('five_minute').size().reset_index(name='bags_counted')

# --- Calculate average bags per minute ---
avg_bags_per_minute = df.groupby('minute')['bags_per_frame'].mean().reset_index()

# --- KPIs at the top ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Cumulative Bag Count", int(df['cumulative_count'].iloc[-1]))
with col2:
    st.metric("Avg Bags per Frame", round(df['bags_per_frame'].mean(), 2))
with col3:
    st.metric("Avg Confidence Score", f"{round(df['confidence'].mean() * 100, 2)}%")
with col4:
    st.metric("Avg Bags per Minute", round(avg_bags_per_minute['bags_per_frame'].mean(), 2))

# --- Visual Analytics: Graphs side by side ---
st.subheader("Visual Analytics")
chart_col1, chart_col2 = st.columns(2)

# Line Chart: Bags Counted Over Time (per 5-minute period, shows decline/idle)
with chart_col1:
    st.subheader("Bags Counted Over Time (per 5 Min)")
    count_chart = alt.Chart(bags_counted_per_five_min).mark_line(point=True, color="#1f77b4").encode(
        x=alt.X("five_minute:O", title="5-Min Period"),
        y=alt.Y("bags_counted:Q", title="Bags Counted"),
        tooltip=["five_minute", "bags_counted"]
    ).properties(
        height=300
    )
    st.altair_chart(count_chart, use_container_width=True)

# Confidence Score Trend (scatter plot from original code)
with chart_col2:
    st.subheader("Confidence Score Trend")
    conf_chart = alt.Chart(df).mark_point().encode(
        x=alt.X("video_time", title="Video Time"),
        y=alt.Y("confidence", title="Confidence Score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("direction", title="Direction"),
        tooltip=["video_time", "confidence", "direction"]
    ).properties(
        height=300
    )
    st.altair_chart(conf_chart, use_container_width=True)

# Heatmap: Baggage Positions
with chart_col1:
    st.subheader("Heatmap of Baggage Positions")
    heatmap = alt.Chart(df).mark_rect().encode(
        x=alt.X("cx", bin=alt.Bin(maxbins=40), title="X Position"),
        y=alt.Y("cy", bin=alt.Bin(maxbins=40), title="Y Position"),
        color=alt.Color("count()", title="Count", scale=alt.Scale(scheme="blues")),
        tooltip=["count()"]
    ).properties(
        height=300
    )
    st.altair_chart(heatmap, use_container_width=True)

# Average Bags per Minute Trend
with chart_col2:
    st.subheader("Average Bags per Minute Trend")
    minute_chart = alt.Chart(avg_bags_per_minute).mark_line(point=True, color="#ff7f0e").encode(
        x=alt.X("minute:O", title="Minute"),
        y=alt.Y("bags_per_frame:Q", title="Avg. Bags per Minute"),
        tooltip=["minute", "bags_per_frame"]
    ).properties(
        height=300
    )
    st.altair_chart(minute_chart, use_container_width=True)

# Detections per Frame Histogram
with chart_col1:
    st.subheader("Detections per Frame")
    hist_chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("detections:Q", bin=alt.Bin(maxbins=20), title="Detections per Frame"),
        y=alt.Y("count():Q", title="Frequency"),
        color=alt.ColorValue("#ff7f0e"),
        tooltip=["detections", "count()"]
    ).properties(
        height=300
    )
    st.altair_chart(hist_chart, use_container_width=True)

# --- Data Diagnostics (below graphs) ---
st.subheader("Data Diagnostics")
st.write(f"Latest timestamp: {df['timestamp'].max()}")
st.write(f"Total rows: {len(df)}")
st.write(f"Unique video_time values: {df['video_time'].nunique()}")
if df['cumulative_count'].nunique() == 1:
    st.warning("Cumulative count is constant. Check tracking script for updates.")
if df['confidence'].nunique() == 1:
    st.warning("Confidence scores are constant. Check tracking script for updates.")
if df['bags_per_frame'].nunique() == 1:
    st.warning("Bags per frame is constant. Check track_id assignments in tracking script.")
st.write("Latest 5 rows:", df[['video_time', 'track_id', 'cumulative_count', 'confidence', 'bags_per_frame', 'direction']].tail(5))

# --- Summary Statistics (at the bottom) ---
st.subheader("Summary Statistics")
st.write(df.describe())

# --- Instructions ---
st.info("Dashboard updates every 2 seconds. Press browser refresh if needed.")

# --- Close DB connection ---
conn.close()