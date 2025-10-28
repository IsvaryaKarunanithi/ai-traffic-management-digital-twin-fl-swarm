import pandas as pd
import numpy as np
import folium
from sklearn.cluster import KMeans
from shapely import wkt
from folium.plugins import MarkerCluster
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Load datasets
edges_df = pd.read_csv("D:/Dissertation II/dataset/mumbai_road_network_edges.csv")
signals_df = pd.read_csv("D:/Dissertation II/dataset/traffic_signals_osm.csv")

# Convert 'geometry' column to Shapely LineString objects
edges_df["geometry"] = edges_df["geometry"].apply(wkt.loads)

# Extract node coordinates from road network edges
nodes = []
for _, row in edges_df.iterrows():
    line = row["geometry"]
    points = [(lat, lon) for lon, lat in line.coords]  # Convert (lon, lat) → (lat, lon)
    nodes.extend(points)  # Add all points from the line to the list of nodes

# Remove duplicates from the nodes list
nodes = list(set(nodes))

# Create a set of node coordinates for fast lookup
node_set = set([(round(lat, 6), round(lon, 6)) for lat, lon in nodes])

# Filter traffic signals based on matching nodes
matching_signals = []
for _, row in signals_df.iterrows():
    signal_coords = (round(row['lat'], 6), round(row['lon'], 6))
    if signal_coords in node_set:
        matching_signals.append(row)

# Convert to DataFrame
matching_signals_df = pd.DataFrame(matching_signals)

# Extract signal coordinates
signal_coords = matching_signals_df[['lat', 'lon']].values

# Determine the number of clusters (e.g., 5)
num_clusters = 5

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=num_clusters, random_state=42)
matching_signals_df['Cluster'] = kmeans.fit_predict(signal_coords)

# Define a color map for road types based on the 'highway' column
road_type_colors = {
    "motorway": "red",
    "primary": "blue",
    "secondary": "green",
    "tertiary": "yellow",
    "residential": "gray",
    "living_street": "purple",
    "service": "orange",
    "unclassified": "brown",
    "other": "pink"
}

# Define a color map for clusters
cluster_colors = ['red', 'blue', 'green', 'purple', 'orange']

# Create base map centered around Mumbai
mumbai_map = folium.Map(location=[19.0760, 72.8777], zoom_start=12)

# Plot the road network (edges) on the map with colors based on the 'highway' column
for _, row in edges_df.iterrows():
    line = row["geometry"]
    points = [(lat, lon) for lon, lat in line.coords]  # Convert (lon, lat) → (lat, lon)
    
    road_type = row.get("highway", "other")  # Default to 'other' if no road type is specified
    road_color = road_type_colors.get(road_type, "pink")  # Use pink as the default color if type is not in the color map
    
    folium.PolyLine(locations=points, color=road_color, weight=2).add_to(mumbai_map)

# Create a MarkerCluster object
marker_cluster = MarkerCluster().add_to(mumbai_map)

# Plot clustered traffic signals
for _, row in matching_signals_df.iterrows():
    cluster_color = cluster_colors[int(row['Cluster']) % len(cluster_colors)]
    folium.Marker(
        [row["lat"], row["lon"]],
        icon=folium.Icon(color=cluster_color),
        popup=f"Cluster: {int(row['Cluster'])}"
    ).add_to(marker_cluster)

# Function to add a legend to the map
def add_legend(map_object, title, color_mapping):
    legend_html = f'''
    <div style="
        position: fixed;
        bottom: 50px;
        left: 50px;
        width: 200px;
        height: {30 + 25 * len(color_mapping)}px;
        background-color: white;
        border:2px solid grey;
        z-index:9999;
        font-size:14px;
        ">
    &nbsp;<b>{title}</b><br>
    '''
    for key, color in color_mapping.items():
        legend_html += f'&nbsp;<i style="background:{color};width:18px;height:18px;float:left;margin-right:8px;"></i>{key}<br>'
    legend_html += '</div>'
    
    map_object.get_root().html.add_child(folium.Element(legend_html))

# Add road type legend
add_legend(mumbai_map, 'Road Types', road_type_colors)

# Save the map as an HTML file
mumbai_map.save("mumbai_digital_twin_with_clusters_and_legend.html")
print(" Mumbai Digital Twin map with clustered traffic signals and legend saved as 'mumbai_digital_twin_with_clusters_and_legend.html'")
#  Load dataset
traffic_df = pd.read_csv("D:/Dissertation II/dataset/mumbai_traffic_data (1).csv")

#  Check dataset validity
if traffic_df.empty:
    raise ValueError(" Error: Dataset is empty! Please check the CSV file.")

#  Extract Latitude and Longitude if stored as a single column
if 'Latitude' not in traffic_df.columns or 'Longitude' not in traffic_df.columns:
    if 'Point' in traffic_df.columns:
        traffic_df[['Latitude', 'Longitude']] = traffic_df['Point'].str.split(',', expand=True).astype(float)
    else:
        raise KeyError(" Error: Latitude & Longitude columns not found!")

#  Drop rows with missing target values
traffic_df = traffic_df.dropna(subset=['Traffic Level'])

#  Convert 'Traffic Level' to integer
traffic_df['Traffic Level'] = traffic_df['Traffic Level'].astype(int)

#  Fill missing values in numerical columns
traffic_df.fillna(traffic_df.select_dtypes(include=['number']).median(), inplace=True)

#  Plot class distribution
traffic_df['Traffic Level'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.xlabel('Traffic Level (0: Low, 1: High)')
plt.ylabel('Count')
plt.title('Traffic Level Distribution')
plt.show()

#  Feature selection
features = ['Latitude', 'Longitude', 'Current Speed', 'Free Flow Speed', 'Confidence']
X = traffic_df[features]
y = traffic_df['Traffic Level']

#  Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#  Split test set before federated training
X_train_global, X_test_global, y_train_global, y_test_global = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

#  Simulate Federated Learning (Clients Training Locally)
num_clients = min(3, len(X_train_global) // 10)
client_datasets = np.array_split(X_train_global, num_clients)
client_labels = np.array_split(y_train_global, num_clients)

local_models = []
for X_client, y_client in zip(client_datasets, client_labels):
    if len(y_client) < 5:
        print(" Skipping client with insufficient data.")
        continue
    
    #  Train local model with class_weight='balanced'
    model = SGDClassifier(loss="log_loss", max_iter=500, random_state=42, class_weight='balanced')
    model.fit(X_client, y_client)
    local_models.append(model)

#  Ensure at least one model was trained
if not local_models:
    raise ValueError(" Error: No models trained! Check data splitting.")

#  Federated Averaging
global_weights = np.mean([model.coef_ for model in local_models], axis=0)
global_intercept = np.mean([model.intercept_ for model in local_models])

#  Global Model
global_model = SGDClassifier(loss="log_loss", max_iter=500, random_state=42)
global_model.coef_ = global_weights
global_model.intercept_ = global_intercept
global_model.classes_ = np.array([0, 1])

print(" Federated Learning Model Trained Successfully!")

# Evaluate Global Model
y_proba = global_model.predict_proba(X_test_global)[:, 1]

#  Apply threshold tuning
custom_threshold = 0.4
y_pred_custom = (y_proba >= custom_threshold).astype(int)

print("\n **Model Evaluation with Threshold = 0.4:**")
print(classification_report(y_test_global, y_pred_custom))

# confusion Matrix
cm = confusion_matrix(y_test_global, y_pred_custom)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Low", "High"])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Federated Learning Model (Threshold = 0.4)")
plt.show()

# Accuracy
accuracy = accuracy_score(y_test_global, y_pred_custom)
print(f" **Global Model Accuracy:** {accuracy:.2f}")
import seaborn as sns

plt.figure(figsize=(8,5))
sns.countplot(x=y_test_global, label="Actual", palette="Blues")
sns.countplot(x=y_pred_custom, label="Predicted", palette="Reds", alpha=0.6)
plt.legend(loc='upper right')
plt.xlabel("Traffic Level (0: Low, 1: High)")
plt.title("Actual vs Predicted Traffic Levels")
plt.show()
from sklearn.metrics import roc_curve, auc

y_proba = global_model.predict_proba(X_test_global)[:,1]
fpr, tpr, _ = roc_curve(y_test_global, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,5))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Federated Model')
plt.legend()
plt.show()
import numpy as np
import pandas as pd
import folium
from scipy.spatial import cKDTree
from pyswarm import pso  # Particle Swarm Optimization Library

# Load traffic signal and congestion data
signals_df = pd.read_csv("D:/Dissertation II/dataset/traffic_signals_osm.csv")
traffic_df = pd.read_csv("D:/Dissertation II/dataset/mumbai_traffic_data (1).csv")

# Extract Latitude and Longitude
traffic_df[['Latitude', 'Longitude']] = traffic_df['Point'].str.split(',', expand=True).astype(float)

# Create KDTree for faster spatial queries
tree = cKDTree(traffic_df[['Latitude', 'Longitude']].values)

# Define fitness function to minimize congestion
def congestion_fitness(signal_timings, signals, traffic_data):
    total_congestion = 0
    
    for i, signal in enumerate(signals):
        lat, lon = signal
        signal_time = signal_timings[i]
        
        # Query the nearest traffic data points within a small radius (0.001 degree)
        distances, idx = tree.query([lat, lon], k=10)  # Only consider the 10 closest points
        congestion_level = np.sum(traffic_data.iloc[idx]['Traffic Level'])
        
        # Compute congestion cost (lower is better)
        total_congestion += congestion_level / (signal_time + 1)  # Adding 1 to avoid division by zero
    
    return total_congestion

# Get traffic signals and their coordinates
signal_coords = list(zip(signals_df['lat'], signals_df['lon']))

# Bounds for signal timings (min 10 sec, max 120 sec)
lb = [10] * len(signal_coords)
ub = [120] * len(signal_coords)

# Run PSO optimization with fewer particles and iterations
best_signal_timings, _ = pso(congestion_fitness, lb, ub, args=(signal_coords, traffic_df), swarmsize=10, maxiter=20)

# Save optimized signal timings to CSV
optimized_df = pd.DataFrame({
    "Latitude": [coord[0] for coord in signal_coords],
    "Longitude": [coord[1] for coord in signal_coords],
    "Optimized Green Time": best_signal_timings
})
optimized_df.to_csv("optimized_signal_timings.csv", index=False)

print(" Optimized signal timings saved to 'optimized_signal_timings.csv'")
import numpy as np
import pandas as pd
import folium
from folium.plugins import MarkerCluster, HeatMap

# Load optimized signal timings
optimized_df = pd.read_csv("optimized_signal_timings.csv")

# Create Folium Map
mumbai_map = folium.Map(location=[19.0760, 72.8777], zoom_start=12)

# Add Marker Cluster
marker_cluster = MarkerCluster().add_to(mumbai_map)

# Define color mapping based on optimized timing
def get_signal_color(time):
    if time > 60:
        return "green"
    elif time > 30:
        return "orange"
    else:
        return "red"

# Add clustered Circle Markers with varying radius
for _, row in optimized_df.iterrows():
    folium.CircleMarker(
        location=[row["Latitude"], row["Longitude"]],
        radius=row["Optimized Green Time"] / 10,  # Scale radius (adjust as per visibility)
        popup=f"Optimized Green Time: {row['Optimized Green Time']:.1f} sec",
        color=get_signal_color(row["Optimized Green Time"]),
        fill=True,
        fill_color=get_signal_color(row["Optimized Green Time"]),
        fill_opacity=0.7
    ).add_to(marker_cluster)

# Optionally, create Heatmap based on green time (longer = less congestion)
heat_data = [
    [row["Latitude"], row["Longitude"], row["Optimized Green Time"]] 
    for _, row in optimized_df.iterrows()
]
HeatMap(heat_data, radius=15, blur=10, max_zoom=1).add_to(mumbai_map)



# Save the map
mumbai_map.save("enhanced_traffic_signal_map.html")
print("Enhanced traffic signal map saved as 'enhanced_traffic_signal_map.html'")
