import streamlit as st
import pandas as pd
import pyarrow.parquet as pq
import os
map_config = {
    "AmbroseValley": {"scale":900, "origin_x":-370, "origin_z":-473},
    "GrandRift": {"scale":581, "origin_x":-290, "origin_z":-290},
    "Lockdown": {"scale":1000, "origin_x":-500, "origin_z":-500}
}

def world_to_minimap(x, z, map_id):

    config = map_config[map_id]

    u = (x - config["origin_x"]) / config["scale"]
    v = (z - config["origin_z"]) / config["scale"]

    pixel_x = u * 1024
    pixel_y = (1 - v) * 1024

    return pixel_x, pixel_y

st.title("LILA Player Journey Visualization Tool")

st.write("Loading gameplay data...")

def load_all_data(folder):
    frames = []

    for root, dirs, files in os.walk(folder):
        for file in files:
            filepath = os.path.join(root, file)

            try:
                table = pq.read_table(filepath)
                df = table.to_pandas()
                frames.append(df)
            except:
                continue

    return pd.concat(frames, ignore_index=True)

# Load data
data = load_all_data("player_data")
coords = data.apply(
    lambda row: world_to_minimap(row["x"], row["z"], row["map_id"]),
    axis=1
)

data["px"] = coords.apply(lambda x: x[0])
data["py"] = coords.apply(lambda x: x[1])
st.write(data[["px", "py"]].head())

coords = data.apply(
    lambda row: world_to_minimap(row["x"], row["z"], row["map_id"]),
    axis=1
)

data["px"] = coords.apply(lambda x: x[0])
data["py"] = coords.apply(lambda x: x[1])

# Decode event column
data["event"] = data["event"].apply(
    lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
)

# Identify bots vs humans
data["player_type"] = data["user_id"].apply(
    lambda x: "Bot" if str(x).isdigit() else "Human"
)

# Show only important columns (for clarity)
st.write("Cleaned Data Preview")
st.dataframe(data[["user_id", "event", "player_type"]].head(20))
selected_map = st.selectbox(
    "Select Map",
    data["map_id"].unique()
)

selected_match = st.selectbox(
    "Select Match",
    data[data["map_id"] == selected_map]["match_id"].unique()
)

filtered = data[
    (data["map_id"] == selected_map) &
    (data["match_id"] == selected_match)
]
filtered["ts_norm"] = (
    filtered["ts"] - filtered["ts"].min()
) / (filtered["ts"].max() - filtered["ts"].min())
def get_phase(t):
    if t < 0.33:
        return "Early"
    elif t < 0.66:
        return "Mid"
    else:
        return "Late"

filtered["phase"] = filtered["ts_norm"].apply(get_phase)
selected_phase = st.radio(
    "Game Phase",
    ["Early", "Mid", "Late"]
)

phase_data = filtered[filtered["phase"] == selected_phase]

from PIL import Image

map_images = {
    "AmbroseValley": "minimaps/AmbroseValley_Minimap.png",
    "GrandRift": "minimaps/GrandRift_Minimap.png",
    "Lockdown": "minimaps/Lockdown_Minimap.jpg"
}

image = Image.open(map_images[selected_map])
st.image(image, width=600)
import plotly.express as px

fig = px.scatter(
    phase_data,
    x="px",
    y="py",
    color="event",
    symbol="player_type"
)

fig.update_yaxes(autorange="reversed")

st.plotly_chart(fig)
import numpy as np

heatmap, xedges, yedges = np.histogram2d(
    filtered["px"],
    filtered["py"],
    bins=50
)
low_density = heatmap < 2   # threshold
ignored_x = []
ignored_y = []

for i in range(len(xedges)-1):
    for j in range(len(yedges)-1):
        if low_density[i][j]:
            ignored_x.append(xedges[i])
            ignored_y.append(yedges[j])
        
view_mode = st.radio(
    "View Mode",
    ["Player Activity", "Ignored Zones"],
    key="view_mode_radio"
)

