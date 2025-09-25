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
st.set_page_config(page_title=f"Backend Monitoring Dashboard – {session_id}", layout="wide")
st.title(f"Backend Monitoring Dashboard – {session_id}")

# --- Cache data to reduce flickering ---
@st.cache_data(show_spinner=False, ttl=2)
def load_data(db_path, table_name):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        df = pd.read_sql_query(f'SELECT * FROM "{table_name}" ORDER BY id DESC LIMIT 200', conn)
        return df, None
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()

# --- Auto-refresh every 2 seconds ---
st_autorefresh(interval=2000, key="datarefresh")

# --- Find latest database file for session ---
pattern = os.path.join(sqlite_dir, f"{session_id}*.db")
db_files = glob.glob(pattern)
if not db_files:
    st.error(f"No database files found for session '{session_id}'. Start the tracking script first.")
    st.stop()

# Pick the most recently modified DB
db_path = max(db_files, key=os.path.getmtime)
st.write(f"📂 Using database: {os.path.basename(db_path)}")

# --- Tabs for multi-page structure ---
tab1, tab2 = st.tabs(["Main Monitoring", "Diagnostics & Summary"])

with tab1:
    # --- Load data ---
    df, error = load_data(db_path, table_name)
    if error:
        st.error(f"Error reading table '{table_name}': {error}")
        st.stop()
    if df.empty:
        st.warning(f"No tracking data found in table '{table_name}'.")
        st.stop()

    # --- Calculate detections per frame ---
    df['detections'] = df.groupby('video_time')['video_time'].transform('count')
    df['bags_per_frame'] = df.groupby('video_time')['track_id'].transform('nunique')

    # --- Calculate video seconds for video sync ---
    df['video_seconds'] = df['video_time'].apply(lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(':'))))) if 'video_time' in df.columns else 0

    # --- Filter for counted rows (down or up, excluding 'any') ---
    df_counted = df[df['direction'].isin(['down', 'up'])]

    # --- Calculate direction distribution ---
    direction_counts = df_counted['direction'].value_counts()

    # --- KPIs at the top ---
    with st.container():
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Cumulative Baggage Count", int(df["cumulative_count"].iloc[0]))
        with col2:
            st.metric("Avg. Detections per Frame", round(df['detections'].mean(), 2))
        with col3:
            st.metric("Avg. Confidence Score", f"{round(df['confidence'].mean() * 100, 2)}%")
        with col4:
            st.metric("Active Tracks", df['track_id'].nunique())

        # Direction breakdown
        col5, col6 = st.columns(2)
        with col5:
            st.metric("Direction: Down", direction_counts.get('down', 0))
        with col6:
            st.metric("Direction: Up", direction_counts.get('up', 0))

    # --- Video and Line Chart side by side ---
    with st.container():
        col1, col2 = st.columns([2, 3])
        with col1:
            st.subheader("Live Video Feed")
            try:
                video_path = r"C:\Users\Oge\Desktop\project\data to label\sample videos\clip 4.mp4"
                latest_seconds = int(df['video_seconds'].iloc[0]) if 'video_seconds' in df.columns and not df['video_seconds'].isna().all() else 0
                st.video(video_path, start_time=latest_seconds)
            except:
                st.warning("Video file not found. Check path.")
        
        with col2:
            st.subheader("Cumulative Count Over Time")
            chart = alt.Chart(df).mark_line(point=True).encode(
                x=alt.X("video_time", title="Video Time"),
                y=alt.Y("cumulative_count", title="Cumulative Count"),
                tooltip=["video_time", "cumulative_count"]
            ).properties(
                height=300
            )
            st.altair_chart(chart, use_container_width=True)

    # --- Additional Monitoring Visuals ---
    chart_row1 = st.columns(2)
    with chart_row1[0]:
        st.subheader("Detections per Frame")
        hist_chart = alt.Chart(df).mark_bar().encode(
            x=alt.X("detections:Q", bin=alt.Bin(maxbins=20), title="Detections per Frame"),
            y=alt.Y("count():Q", title="Frequency"),
            color=alt.ColorValue("#ff7f0e")
        ).properties(
            height=300
        )
        st.altair_chart(hist_chart, use_container_width=True)

    with chart_row1[1]:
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

    # --- Recent Logs ---
    with st.container():
        st.subheader("Recent Tracking Logs")
        recent_df = df[["timestamp", "track_id", "cx", "cy", "direction", "confidence", "cumulative_count"]].head(20)
        st.dataframe(recent_df, use_container_width=True)

with tab2:
    st.subheader("Data Diagnostics")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        df_diag = pd.read_sql_query(f'SELECT * FROM "{table_name}" ORDER BY id DESC LIMIT 5', conn)
        st.write(f"Latest timestamp: {df_diag['timestamp'].iloc[0] if not df_diag.empty else 'N/A'}")
        st.write(f"Total rows: {len(df_diag)}")
        st.write(f"Unique video_time values: {df_diag['video_time'].nunique() if 'video_time' in df_diag.columns else 0}")
        if df_diag['cumulative_count'].nunique() == 1:
            st.warning("Cumulative count is constant. Check tracking script for updates.")
        if df_diag['confidence'].nunique() == 1:
            st.warning("Confidence scores are constant. Check tracking script for updates.")
        if df_diag['bags_per_frame'].nunique() == 1:
            st.warning("Bags per frame is constant. Check track_id assignments in tracking script.")
        st.write("Latest 5 rows:", df_diag[['video_time', 'track_id', 'cumulative_count', 'confidence', 'direction']].tail(5))
    except:
        st.write("Unable to fetch diagnostics.")

    st.subheader("Summary Statistics")
    try:
        df_stats = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
        st.write(df_stats.describe())
    except:
        st.write("Unable to fetch summary statistics.")
    conn.close()

# --- Instructions ---
st.info("Dashboard updates every 2 seconds automatically.")