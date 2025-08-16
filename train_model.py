# train_model.py (scikit-learn version - no PyCaret issues)
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os
import random
import matplotlib.pyplot as plt

def generate_synthetic_data(num_samples=500):
    """Generates a synthetic dataset of phishing and benign URL features."""
    print("Generating synthetic dataset...")

    features = [
        'having_IP_Address', 'URL_Length', 'Shortining_Service',
        'having_At_Symbol', 'double_slash_redirecting', 'Prefix_Suffix',
        'having_Sub_Domain', 'SSLfinal_State', 'URL_of_Anchor', 'Links_in_tags',
        'SFH', 'Abnormal_URL'
    ]

    num_phishing = num_samples // 2
    num_benign = num_samples - num_phishing

    phishing_data = {
        'having_IP_Address': np.random.choice([1, -1], num_phishing, p=[0.3, 0.7]),
        'URL_Length': np.random.choice([1, 0, -1], num_phishing, p=[0.5, 0.4, 0.1]),
        'Shortining_Service': np.random.choice([1, -1], num_phishing, p=[0.6, 0.4]),
        'having_At_Symbol': np.random.choice([1, -1], num_phishing, p=[0.4, 0.6]),
        'double_slash_redirecting': np.random.choice([1, -1], num_phishing, p=[0.3, 0.7]),
        'Prefix_Suffix': np.random.choice([1, -1], num_phishing, p=[0.7, 0.3]),
        'having_Sub_Domain': np.random.choice([1, 0, -1], num_phishing, p=[0.6, 0.3, 0.1]),
        'SSLfinal_State': np.random.choice([-1, 0, 1], num_phishing, p=[0.6, 0.3, 0.1]),
        'URL_of_Anchor': np.random.choice([-1, 0, 1], num_phishing, p=[0.5, 0.3, 0.2]),
        'Links_in_tags': np.random.choice([-1, 0, 1], num_phishing, p=[0.4, 0.4, 0.2]),
        'SFH': np.random.choice([-1, 0, 1], num_phishing, p=[0.7, 0.2, 0.1]),
        'Abnormal_URL': np.random.choice([1, -1], num_phishing, p=[0.5, 0.5])
    }

    benign_data = {
        'having_IP_Address': np.random.choice([1, -1], num_benign, p=[0.05, 0.95]),
        'URL_Length': np.random.choice([1, 0, -1], num_benign, p=[0.1, 0.6, 0.3]),
        'Shortining_Service': np.random.choice([1, -1], num_benign, p=[0.1, 0.9]),
        'having_At_Symbol': np.random.choice([1, -1], num_benign, p=[0.05, 0.95]),
        'double_slash_redirecting': np.random.choice([1, -1], num_benign, p=[0.05, 0.95]),
        'Prefix_Suffix': np.random.choice([1, -1], num_benign, p=[0.1, 0.9]),
        'having_Sub_Domain': np.random.choice([1, 0, -1], num_benign, p=[0.1, 0.4, 0.5]),
        'SSLfinal_State': np.random.choice([-1, 0, 1], num_benign, p=[0.05, 0.15, 0.8]),
        'URL_of_Anchor': np.random.choice([-1, 0, 1], num_benign, p=[0.1, 0.2, 0.7]),
        'Links_in_tags': np.random.choice([-1, 0, 1], num_benign, p=[0.1, 0.2, 0.7]),
        'SFH': np.random.choice([-1, 0, 1], num_benign, p=[0.1, 0.1, 0.8]),
        'Abnormal_URL': np.random.choice([1, -1], num_benign, p=[0.1, 0.9])
    }

    df_phishing = pd.DataFrame(phishing_data)
    df_benign = pd.DataFrame(benign_data)

    df_phishing['label'] = 1
    df_benign['label'] = 0

    final_df = pd.concat([df_phishing, df_benign], ignore_index=True)
    return final_df.sample(frac=1).reset_index(drop=True)

def generate_threat_attribution_data(n_samples=1000):
    """Generate synthetic threat data with three distinct threat actor profiles."""
    print("Generating threat attribution dataset...")
    
    threat_profiles = {
        'state_sponsored': 0.3,
        'organized_cybercrime': 0.4,
        'hacktivist': 0.3
    }
    
    data = []
    
    for profile, proportion in threat_profiles.items():
        n_profile_samples = int(n_samples * proportion)
        
        for _ in range(n_profile_samples):
            if profile == 'state_sponsored':
                row = {
                    'SSLfinal_State': 1,
                    'Prefix_Suffix': 1,
                    'having_IP_Address': 0,
                    'Shortining_Service': 0,
                    'has_political_keyword': 0,
                    'url_length': random.randint(50, 100),
                    'domain_age': random.randint(365, 3650),
                    'suspicious_words': random.randint(0, 2),
                    'threat_actor_type': 'state_sponsored'
                }
            elif profile == 'organized_cybercrime':
                row = {
                    'SSLfinal_State': random.choice([0, 1]),
                    'Prefix_Suffix': random.choice([0, 1]),
                    'having_IP_Address': 1,
                    'Shortining_Service': 1,
                    'has_political_keyword': 0,
                    'url_length': random.randint(20, 150),
                    'domain_age': random.randint(1, 365),
                    'suspicious_words': random.randint(2, 8),
                    'threat_actor_type': 'organized_cybercrime'
                }
            elif profile == 'hacktivist':
                row = {
                    'SSLfinal_State': random.choice([0, 1]),
                    'Prefix_Suffix': 0,
                    'having_IP_Address': random.choice([0, 1]),
                    'Shortining_Service': random.choice([0, 1]),
                    'has_political_keyword': 1,
                    'url_length': random.randint(30, 80),
                    'domain_age': random.randint(30, 365),
                    'suspicious_words': random.randint(1, 5),
                    'threat_actor_type': 'hacktivist'
                }
            
            data.append(row)
    
    random.shuffle(data)
    return pd.DataFrame(data)

def train():
    """Train phishing detection model using scikit-learn."""
    model_path = 'models/phishing_url_detector.pkl'
    plot_path = 'models/feature_importance.png'

    if os.path.exists(model_path):
        print("Model already exists. Skipping training.")
        return

    data = generate_synthetic_data()
    os.makedirs('data', exist_ok=True)
    data.to_csv('data/phishing_synthetic.csv', index=False)

    print("Training Random Forest model...")
    
    # Prepare data
    X = data.drop('label', axis=1)
    y = data['label']
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    print("Saving model...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, model_path)
    
    # Create feature importance plot
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    plt.bar(feature_importance['feature'], feature_importance['importance'])
    plt.xticks(rotation=45, ha='right')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Model and plot saved successfully.")

def train_threat_attribution():
    """Train threat attribution clustering model using scikit-learn."""
    print("Starting threat attribution training...")
    
    threat_data = generate_threat_attribution_data(1000)
    
    os.makedirs('data', exist_ok=True)
    threat_data.to_csv('data/threat_data.csv', index=False)
    print("Threat data saved to data/threat_data.csv")
    
    print("Training clustering model...")
    
    # Prepare data for clustering (exclude non-numeric columns)
    clustering_features = ['SSLfinal_State', 'Prefix_Suffix', 'having_IP_Address', 
                          'Shortining_Service', 'has_political_keyword', 'url_length', 
                          'domain_age', 'suspicious_words']
    
    X = threat_data[clustering_features]
    
    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train K-means
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Add cluster assignments to data
    threat_data['Cluster'] = clusters
    
    print("Analyzing threat profiles...")
    cluster_analysis = {}
    
    for cluster_id in threat_data['Cluster'].unique():
        cluster_data = threat_data[threat_data['Cluster'] == cluster_id]
        
        profile = {
            'size': len(cluster_data),
            'avg_ssl_usage': cluster_data['SSLfinal_State'].mean(),
            'avg_ip_usage': cluster_data['having_IP_Address'].mean(),
            'avg_shortening': cluster_data['Shortining_Service'].mean(),
            'avg_political': cluster_data['has_political_keyword'].mean(),
            'avg_url_length': cluster_data['url_length'].mean(),
            'avg_suspicious_words': cluster_data['suspicious_words'].mean()
        }
        
        if profile['avg_ssl_usage'] > 0.8 and profile['avg_political'] < 0.2:
            threat_type = 'State-Sponsored'
        elif profile['avg_ip_usage'] > 0.7 and profile['avg_shortening'] > 0.7:
            threat_type = 'Organized Cybercrime'
        elif profile['avg_political'] > 0.7:
            threat_type = 'Hacktivist'
        else:
            threat_type = 'Unknown'
        
        profile['threat_type'] = threat_type
        cluster_analysis[cluster_id] = profile
    
    threat_data.to_csv('data/clustered_threat_data.csv', index=False)
    
    # Save models
    joblib.dump(kmeans, 'models/threat_clustering_model.pkl')
    joblib.dump(scaler, 'models/threat_scaler.pkl')
    
    print("Threat attribution training complete!")
    print("\nThreat Profile Analysis:")
    for cluster_id, profile in cluster_analysis.items():
        print(f"Cluster {cluster_id}: {profile['threat_type']}")
        print(f"  Size: {profile['size']}")
        print(f"  SSL Usage: {profile['avg_ssl_usage']:.2f}")
        print(f"  IP Usage: {profile['avg_ip_usage']:.2f}")
        print(f"  Political Keywords: {profile['avg_political']:.2f}")
        print()

if __name__ == "__main__":
    print("=== Training Phishing Detection Model ===")
    train()
    
    print("\n=== Training Threat Attribution Model ===")
    train_threat_attribution()
    
    print("\n=== All training complete! ===")