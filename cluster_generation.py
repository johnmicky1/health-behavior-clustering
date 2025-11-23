import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# --- 1. Prepare/Load Your Data ---
# Create a synthetic dataset that aligns with your described groups:
# Features: Age (years), Health_Consciousness (score 1-10)

data = {
    'Age': [22, 25, 20, 65, 70, 68, 21, 24, 60, 19, 72, 23],
    'Health_Consciousness': [9, 8, 7, 2, 1, 3, 6, 5, 2, 4, 1, 6]
}
df = pd.DataFrame(data)

# NOTE: In a real-world scenario, 'Student' would often be inferred 
# from other features or a 'Student' binary column, but here we use 
# Age as the primary driver for Young/Older/Student.

# --- 2. Feature Scaling (Crucial for K-Means) ---
# K-Means relies on distance, so features should be on a similar scale.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['Age', 'Health_Consciousness']])
X_scaled_df = pd.DataFrame(X_scaled, columns=['Age_Scaled', 'Health_Consciousness_Scaled'])


# --- 3. Apply K-Means Clustering ---
# We specify n_clusters=3 for the three groups you defined.
NUM_CLUSTERS = 3
kmeans = KMeans(n_clusters=NUM_CLUSTERS, 
                init='k-means++', # Smart initialization method
                n_init=10,         # Run 10 times with different seeds
                random_state=42)

# Fit the model and predict the cluster labels
df['Cluster'] = kmeans.fit_predict(X_scaled)


# --- 4. Analyze and Interpret Clusters ---

print("--- Cluster Centers (on Scaled Data) ---")
# The cluster centers help interpret the meaning of each cluster
centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=['Age_Mean', 'Health_Consciousness_Mean'])
centers_df['Group_Label'] = [
    "Group 1: Young, Health Conscious",
    "Group 2: Older, Low Health Conscious",
    "Group 3: Students, Medium Health Conscious"
] # Placeholder - must be assigned based on analysis below

print(centers_df)
print("\n--- Data with Assigned Clusters ---")
print(df)

# Assigning Labels to the groups based on the Centers:
# We sort the centers by Age to easily match the groups.
sorted_centers = centers_df.sort_values(by='Age_Mean').reset_index(drop=True)

# Interpretation (based on the sorted centers):
# Cluster 0 (Youngest): Corresponds to Group 1 or 3
# Cluster 1 (Middle Age/Younger Older): Corresponds to a blend or a group like Group 3
# Cluster 2 (Oldest): Corresponds to Group 2

# You would manually examine the centers to assign the final labels.
# For example, if:
# - Center with lowest Age has high Health_Consciousness -> Group 1
# - Center with highest Age has low Health_Consciousness -> Group 2
# - Remaining center -> Group 3