from sklearn.cluster import KMeans
from src.config import RANDOM_STATE, MAX_K_CLUSTERS

def find_optimal_k(X_scaled):
    """
    Calculates Inertia for K=1 to MAX_K_CLUSTERS using the Elbow Method.
    Returns a list of inertia scores.
    """
    inertia_list = []
    k_range = range(1, MAX_K_CLUSTERS + 1)
    
    print(f"--- Running Elbow Method: Testing K=1 to {MAX_K_CLUSTERS} ---")
    
    for k in k_range:
        # init='k-means++' for smart initialization (prevents bad starts)
        # n_init=10 is used for robust training
        kmeans = KMeans(n_clusters=k, init='k-means++', 
                        random_state=RANDOM_STATE, n_init=10)
        kmeans.fit(X_scaled)
        inertia_list.append(kmeans.inertia_)
        
    return inertia_list

def train_model(X_scaled, optimal_k):
    """
    Trains the final K-Means model with the chosen optimal K.
    """
    print(f"--- Training Final Model with K={optimal_k} ---")
    kmeans = KMeans(n_clusters=optimal_k, init='k-means++', 
                    random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    print("Model Training Complete.")
    return kmeans, cluster_labels