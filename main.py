import pandas as pd
import matplotlib.pyplot as plt
from src.config import file_path, OPTIMAL_K, MAX_K_CLUSTERS, FEATURES
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.modeling import find_optimal_k, train_model

# --- Visualization is placed here for simplicity in this flow ---
# In a true system, you'd put this in src/visualization.py
def plot_elbow(inertia_list):
    """Plots the inertia to visually identify the elbow."""
    k_range = range(1, MAX_K_CLUSTERS + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, inertia_list, marker='o', linestyle='--')
    plt.title('The Elbow Method for Optimal K')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia (WCSS)')
    plt.xticks(k_range)
    plt.grid(True)
    plt.show()

def plot_final_clusters_and_analyze(df, labels, model, scaler):
    """
    Plots the final clusters and prints the business interpretation (centroids).
    """
    print("\n--- [ACTIONABLE INSIGHTS] ---")
    
    # 1. Inverse Transform Centroids for Interpretation
    centroids_scaled = model.cluster_centers_
    # Use the scaler to convert normalized centers back to original units (k$)
    centroids_original = scaler.inverse_transform(centroids_scaled)
    
    # Create the analysis summary
    centroid_df = pd.DataFrame(centroids_original, columns=FEATURES)
    centroid_df.index.name = 'Cluster_ID'
    
    print("\n--- BUSINESS PERSONAS (Centroids in k$) ---")
    print(centroid_df)
    
    # 2. Visualization (Using the original DF with labels)
    df['Cluster_Label'] = labels
    plt.figure(figsize=(10, 7))
    plt.scatter(df[FEATURES[0]], df[FEATURES[1]], c=labels, cmap='viridis', s=60, edgecolor='k')
    
    # Plot Centroids as large red 'X's
    plt.scatter(centroid_df[FEATURES[0]], centroid_df[FEATURES[1]], 
                s=300, c='red', marker='X', label='Centroids', edgecolor='black')
    
    plt.title(f'Customer Segments (K={OPTIMAL_K})')
    plt.xlabel(FEATURES[0])
    plt.ylabel(FEATURES[1])
    plt.legend()
    plt.grid(True)
    plt.show()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("--- CUSTOMER SEGMENTATION PIPELINE START ---")
    
    # Phase 1: Load Data
    raw_df = load_data(file_path)
    if raw_df is None:
        exit()
        
    # Phase 2: Preprocess
    X_scaled, scaler_obj = preprocess_data(raw_df)
    
    # Phase 3: Optimization - Find K (The Elbow)
    inertia_scores = find_optimal_k(X_scaled)
    plot_elbow(inertia_scores)
    
    # Phase 4: Model Training (We use the predefined OPTIMAL_K=5)
    model, labels = train_model(X_scaled, OPTIMAL_K)
    
    # Phase 5: Analysis and Visualization
    plot_final_clusters_and_analyze(raw_df, labels, model, scaler_obj)
    
    print("--- PIPELINE COMPLETE ---")