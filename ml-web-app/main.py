import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Vande Bharat Recommendation System", layout="wide")

st.title("🚄 Vande Bharat Train Recommendation System")

# =============================
# LOAD DATA
# =============================
try:
    df = pd.read_csv(r"C:\Users\AMRUDAVARSHINI\OneDrive\Documents\ml-web-app\Vande Bharat Jan- 2024 - Vande Bharat.csv")
    st.success("✅ Dataset Loaded Successfully")
except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

# =============================
# PREVIEW DATA
# =============================
st.subheader("📋 Preview Dataset")
st.dataframe(df.head())

# =============================
# CLEANING FUNCTIONS
# =============================
def extract_number(value):
    if pd.isna(value):
        return np.nan
    value = str(value).replace('\xa0', ' ')
    match = re.search(r'(\d+(\.\d+)?)', value)
    return float(match.group(1)) if match else np.nan

def convert_travel_time_to_minutes(value):
    if pd.isna(value):
        return np.nan
    value = str(value)
    hours = re.search(r'(\d+)h', value)
    minutes = re.search(r'(\d+)m', value)
    h = int(hours.group(1)) if hours else 0
    m = int(minutes.group(1)) if minutes else 0
    return h * 60 + m

# =============================
# DATA PREPROCESSING
# =============================
df['Distance_km'] = df['Distance'].apply(extract_number)
df['Max_Speed_kmph'] = df['Speed'].apply(extract_number)
df['Average_Speed_kmph'] = df['Average Speed'].apply(extract_number)
df['Occupancy_Percent'] = df['Average occupancy'].apply(extract_number)
df['Travel_Time_Minutes'] = df['Travel Time'].apply(convert_travel_time_to_minutes)

# Convert No. of Cars
df['No. of Cars'] = pd.to_numeric(df['No. of Cars'], errors='coerce')

# Select important features
features = df[['Average_Speed_kmph', 'Travel_Time_Minutes', 'Occupancy_Percent', 'No. of Cars']].copy()
features = features.dropna()

# Keep aligned dataframe
df = df.loc[features.index].copy()

st.subheader("✅ Cleaned Dataset")
st.dataframe(df[['Train Name', 'Train Number', 'Originating City', 'Terminal City',
                 'Average_Speed_kmph', 'Travel_Time_Minutes', 'Occupancy_Percent', 'No. of Cars']].head())

# =============================
# SCORING LOGIC
# =============================
st.subheader("📊 Train Recommendation Score")

# Normalize features
scaler = MinMaxScaler()
scaled = pd.DataFrame(
    scaler.fit_transform(features),
    columns=features.columns,
    index=features.index
)

# Scoring formula
# Higher speed and cars are better
# Lower travel time and occupancy are better
df['Recommendation_Score'] = (
    0.35 * scaled['Average_Speed_kmph'] +
    0.20 * (1 - scaled['Travel_Time_Minutes']) +
    0.25 * (1 - scaled['Occupancy_Percent']) +
    0.20 * scaled['No. of Cars']
)

# =============================
# LABEL RECOMMENDATION
# =============================
def assign_label(score):
    if score >= 0.75:
        return "Best"
    elif score >= 0.55:
        return "Better"
    elif score >= 0.35:
        return "Good"
    else:
        return "Poor"

df['Recommendation_Label'] = df['Recommendation_Score'].apply(assign_label)

# Show all train scores
st.dataframe(
    df[['Train Name', 'Train Number', 'Originating City', 'Terminal City',
        'Average_Speed_kmph', 'Travel_Time_Minutes', 'Occupancy_Percent',
        'No. of Cars', 'Recommendation_Score', 'Recommendation_Label']]
    .sort_values(by='Recommendation_Score', ascending=False)
)

# =============================
# TOP BEST TRAINS
# =============================
st.subheader("🏆 Top Recommended Trains")
top_trains = df.sort_values(by='Recommendation_Score', ascending=False).head(5)
st.dataframe(
    top_trains[['Train Name', 'Train Number', 'Originating City', 'Terminal City',
                'Recommendation_Score', 'Recommendation_Label']]
)


st.subheader("🔎 Find Best Train for Your Route")

source_list = sorted(df['Originating City'].dropna().unique())
destination_list = sorted(df['Terminal City'].dropna().unique())

source = st.selectbox("Select Originating City", source_list)
destination = st.selectbox("Select Terminal City", destination_list)

if st.button("Recommend Best Train"):
    route_df = df[
        (df['Originating City'] == source) &
        (df['Terminal City'] == destination)
    ].copy()

    if not route_df.empty:
        best_train = route_df.sort_values(by='Recommendation_Score', ascending=False).iloc[0]

        st.success("✅ Best Train Recommended")

        st.write(f"### 🚄 Train Name: {best_train['Train Name']}")
        st.write(f"**Train Number:** {best_train['Train Number']}")
        st.write(f"**Route:** {best_train['Originating City']} → {best_train['Terminal City']}")
        st.write(f"**Average Speed:** {best_train['Average_Speed_kmph']} km/h")
        st.write(f"**Travel Time:** {best_train['Travel_Time_Minutes']} minutes")
        st.write(f"**Occupancy:** {best_train['Occupancy_Percent']}%")
        st.write(f"**No. of Cars:** {best_train['No. of Cars']}")
        st.write(f"**Recommendation Score:** {round(best_train['Recommendation_Score'], 3)}")
        st.write(f"**Category:** {best_train['Recommendation_Label']}")

        st.info("This train is recommended because it has a better balance of speed, travel time, occupancy, and coach capacity.")
    else:
        st.warning("⚠️ No direct train found for this route in the dataset.")

# =============================
# USER PREFERENCE BASED RECOMMENDATION
# =============================
st.subheader("✏️ Personalized Recommendation")

pref_speed = st.slider("Preferred Minimum Average Speed (km/h)", 50, 120, 80)
pref_occupancy = st.slider("Preferred Maximum Occupancy (%)", 50, 150, 100)
pref_time = st.slider("Preferred Maximum Travel Time (minutes)", 200, 700, 500)

if st.button("Get Personalized Recommendation"):
    filtered_df = df[
        (df['Average_Speed_kmph'] >= pref_speed) &
        (df['Occupancy_Percent'] <= pref_occupancy) &
        (df['Travel_Time_Minutes'] <= pref_time)
    ].copy()

    if not filtered_df.empty:
        filtered_df = filtered_df.sort_values(by='Recommendation_Score', ascending=False)
        st.success("✅ Matching Trains Found")
        st.dataframe(
            filtered_df[['Train Name', 'Train Number', 'Originating City', 'Terminal City',
                         'Average_Speed_kmph', 'Travel_Time_Minutes', 'Occupancy_Percent',
                         'No. of Cars', 'Recommendation_Score', 'Recommendation_Label']]
        )
    else:
        st.warning("⚠️ No trains matched your preferences.")