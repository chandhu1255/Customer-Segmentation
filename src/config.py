file_path = "data/customer_data.csv"
# We only use Income and Score because the EDA scatter plot showed they have clear clusters.
FEATURES = ['Annual Income (k$)', 'Spending Score (1-100)']
RANDOM_STATE = 42
MAX_K_CLUSTERS = 10 # Max number of K to test in the Elbow Method
OPTIMAL_K = 5 # Based on standard analysis of this specific dataset