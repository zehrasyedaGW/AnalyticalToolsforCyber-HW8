import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# Page configuration
st.set_page_config(
    page_title="Prescriptive DGA Detector",
    page_icon="???",
    layout="wide"
)

def load_phishing_model():
    """Load the trained phishing detection model"""
    try:
        model = joblib.load('models/phishing_url_detector.pkl')
        return model
    except:
        st.error("Phishing detection model not found. Please run train_model.py first.")
        return None

def load_threat_model():
    """Load the trained clustering model"""
    try:
        model = joblib.load('models/threat_clustering_model.pkl')
        scaler = joblib.load('models/threat_scaler.pkl')
        return model, scaler
    except:
        st.error("Threat attribution model not found. Please run train_model.py first.")
        return None, None

def predict_phishing(url_features, model):
    """Predict if URL is phishing"""
    if model is None:
        return None
    
    # Prepare input data
    input_df = pd.DataFrame([url_features])
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]  # Probability of phishing
    
    return prediction, probability

def predict_threat_profile(input_data, model, scaler):
    """Predict threat profile for new data"""
    if model is None or scaler is None:
        return None
    
    # Prepare input data for clustering
    clustering_features = ['SSLfinal_State', 'Prefix_Suffix', 'having_IP_Address', 
                          'Shortining_Service', 'has_political_keyword', 'url_length', 
                          'domain_age', 'suspicious_words']
    
    # Create a sample data point with the input features
    # We need to map the URL features to clustering features
    sample_data = {
        'SSLfinal_State': input_data.get('SSLfinal_State', 0),
        'Prefix_Suffix': input_data.get('Prefix_Suffix', 0),
        'having_IP_Address': input_data.get('having_IP_Address', 0),
        'Shortining_Service': input_data.get('Shortining_Service', 0),
        'has_political_keyword': 0,  # Default value
        'url_length': 50,  # Default value
        'domain_age': 365,  # Default value
        'suspicious_words': 2  # Default value
    }
    
    input_df = pd.DataFrame([sample_data])
    X = input_df[clustering_features]
    
    # Scale and predict
    X_scaled = scaler.transform(X)
    cluster_id = model.predict(X_scaled)[0]
    
    return cluster_id

def get_threat_actor_description(cluster_id):
    """Get description of threat actor based on cluster ID"""
    threat_descriptions = {
        0: {
            'name': 'State-Sponsored',
            'description': 'Highly sophisticated attackers with significant resources. They use advanced techniques including valid SSL certificates and deceptive methods. Their attacks are typically targeted, well-planned, and designed to avoid detection.',
            'motivations': 'Espionage, political objectives, national security',
            'methods': 'Advanced persistent threats (APTs), zero-day exploits, social engineering'
        },
        1: {
            'name': 'Organized Cybercrime',
            'description': 'High-volume attackers focused on financial gain. They use aggressive techniques including URL shortening, IP-based attacks, and abnormal URL structures. Their attacks are designed for maximum reach and profit.',
            'motivations': 'Financial gain, data theft, ransomware',
            'methods': 'Phishing campaigns, credential harvesting, malware distribution'
        },
        2: {
            'name': 'Hacktivist',
            'description': 'Opportunistic attackers with political or ideological motivations. They use a mix of tactics and often target organizations based on their political stance or perceived injustices.',
            'motivations': 'Political activism, ideological beliefs, protest',
            'methods': 'Website defacement, data leaks, DDoS attacks'
        }
    }
    
    return threat_descriptions.get(cluster_id, {
        'name': 'Unknown',
        'description': 'Threat actor profile could not be determined.',
        'motivations': 'Unknown',
        'methods': 'Unknown'
    })

def display_threat_analysis():
    """Display threat analysis dashboard"""
    st.header("??? Threat Attribution Analysis")
    
    # Load model
    model, scaler = load_threat_model()
    if model is None:
        return
    
    # Load clustered data
    try:
        clustered_data = pd.read_csv('data/clustered_threat_data.csv')
    except:
        st.error("Clustered data not found. Please run train_model.py first.")
        return
    
    # Display cluster statistics
    st.subheader("Threat Actor Clusters")
    
    # Create cluster summary
    cluster_summary = clustered_data.groupby('Cluster').agg({
        'SSLfinal_State': 'mean',
        'having_IP_Address': 'mean',
        'Shortining_Service': 'mean',
        'has_political_keyword': 'mean',
        'url_length': 'mean',
        'suspicious_words': 'mean'
    }).round(3)
    
    st.dataframe(cluster_summary)
    
    # Visualize clusters
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Cluster Visualization")
        fig = px.scatter(
            clustered_data, 
            x='url_length', 
            y='suspicious_words',
            color='Cluster',
            title='Threat Clusters by URL Length vs Suspicious Words'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Feature Characteristics by Cluster")
        features = ['SSLfinal_State', 'having_IP_Address', 'Shortining_Service', 'has_political_keyword']
        
        fig = go.Figure()
        for cluster in clustered_data['Cluster'].unique():
            cluster_data = clustered_data[clustered_data['Cluster'] == cluster]
            values = [cluster_data[feature].mean() for feature in features]
            
            fig.add_trace(go.Bar(
                name=f'Cluster {cluster}',
                x=features,
                y=values
            ))
        
        fig.update_layout(
            title='Feature Characteristics by Cluster',
            xaxis_title='Features',
            yaxis_title='Average Value'
        )
        st.plotly_chart(fig, use_container_width=True)

def main():
    st.title("??? Prescriptive DGA Detector with Threat Attribution")
    
    # Sidebar for navigation
    page = st.sidebar.selectbox(
        "Choose a page",
        ["?? Home", "?? DGA Detection", "??? Threat Attribution", "?? Model Training"]
    )
    
    if page == "?? Home":
        st.header("Welcome to the Prescriptive DGA Detector")
        st.write("""
        This application combines:
        1. **AutoML** for rapid model development
        2. **Explainable AI (XAI)** for decision transparency
        3. **Threat Attribution** for identifying threat actor profiles
        
        ### Features:
        - **DGA Detection**: Classify domains as legitimate or DGA-generated
        - **Threat Attribution**: Identify threat actor profiles (State-Sponsored, Organized Cybercrime, Hacktivist)
        - **Model Training**: Train and retrain models with new data
        """)
        
        # Quick stats
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Models Available", "2")
        with col2:
            st.metric("Threat Profiles", "3")
        with col3:
            st.metric("Features Analyzed", "12+")
        
    elif page == "?? DGA Detection":
        st.header("?? DGA Detection")
        
        # Load models
        phishing_model = load_phishing_model()
        threat_model, threat_scaler = load_threat_model()
        
        if phishing_model is None:
            st.error("Please train the model first using the Model Training page.")
            return
        
        # Input form
        st.subheader("Enter URL Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            having_ip = st.selectbox("Has IP Address", [-1, 0, 1], help="-1: No, 0: Maybe, 1: Yes")
            url_length = st.selectbox("URL Length", [-1, 0, 1], help="-1: Short, 0: Medium, 1: Long")
            shortening_service = st.selectbox("Uses URL Shortening", [-1, 1], help="-1: No, 1: Yes")
            at_symbol = st.selectbox("Has @ Symbol", [-1, 1], help="-1: No, 1: Yes")
            double_slash = st.selectbox("Double Slash Redirect", [-1, 1], help="-1: No, 1: Yes")
            prefix_suffix = st.selectbox("Prefix/Suffix", [-1, 1], help="-1: No, 1: Yes")
        
        with col2:
            sub_domain = st.selectbox("Has Sub Domain", [-1, 0, 1], help="-1: No, 0: Maybe, 1: Yes")
            ssl_state = st.selectbox("SSL State", [-1, 0, 1], help="-1: Invalid, 0: Unknown, 1: Valid")
            url_anchor = st.selectbox("URL of Anchor", [-1, 0, 1], help="-1: External, 0: Same, 1: Internal")
            links_tags = st.selectbox("Links in Tags", [-1, 0, 1], help="-1: External, 0: Same, 1: Internal")
            sfh = st.selectbox("Server Form Handler", [-1, 0, 1], help="-1: External, 0: Same, 1: Internal")
            abnormal_url = st.selectbox("Abnormal URL", [-1, 1], help="-1: No, 1: Yes")
        
        if st.button("?? Analyze URL"):
            # Prepare features
            features = {
                'having_IP_Address': having_ip,
                'URL_Length': url_length,
                'Shortining_Service': shortening_service,
                'having_At_Symbol': at_symbol,
                'double_slash_redirecting': double_slash,
                'Prefix_Suffix': prefix_suffix,
                'having_Sub_Domain': sub_domain,
                'SSLfinal_State': ssl_state,
                'URL_of_Anchor': url_anchor,
                'Links_in_tags': links_tags,
                'SFH': sfh,
                'Abnormal_URL': abnormal_url
            }
            
            # Step 1: Classification prediction
            phishing_result = predict_phishing(features, phishing_model)
            
            if phishing_result:
                prediction, probability = phishing_result
                
                st.subheader("?? Analysis Results")
                
                col1, col2 = st.columns(2)
                with col1:
                    if prediction == 1:
                        st.error("?? **MALICIOUS URL DETECTED**")
                    else:
                        st.success("? **BENIGN URL**")
                
                with col2:
                    st.metric("Confidence", f"{probability:.2%}")
                
                # Step 2: Threat attribution (only if malicious)
                if prediction == 1 and threat_model is not None:
                    st.subheader("??? Threat Attribution")
                    
                    # Predict threat profile
                    cluster_id = predict_threat_profile(features, threat_model, threat_scaler)
                    
                    if cluster_id is not None:
                        threat_info = get_threat_actor_description(cluster_id)
                        
                        st.info(f"**Predicted Threat Actor: {threat_info['name']}**")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Description:**")
                            st.write(threat_info['description'])
                        
                        with col2:
                            st.write("**Motivations:**")
                            st.write(threat_info['motivations'])
                            st.write("**Methods:**")
                            st.write(threat_info['methods'])
                
                # Show feature importance
                st.subheader("?? Feature Analysis")
                st.write("Key features that influenced this decision:")
                
                # Simple feature analysis
                suspicious_features = []
                for feature, value in features.items():
                    if value == 1:  # Suspicious indicators
                        suspicious_features.append(f"? {feature}")
                    elif value == -1:  # Legitimate indicators
                        suspicious_features.append(f"? {feature}")
                
                if suspicious_features:
                    st.write("**Suspicious Indicators:**")
                    for feature in suspicious_features:
                        st.write(f"- {feature}")
        
    elif page == "??? Threat Attribution":
        display_threat_analysis()
        
    elif page == "?? Model Training":
        st.header("?? Model Training")
        
        if st.button("?? Train All Models"):
            with st.spinner("Training models... This may take a few minutes."):
                try:
                    # Run training
                    import subprocess
                    result = subprocess.run(['python', 'train_model.py'], 
                                          capture_output=True, text=True, timeout=300)
                    
                    if result.returncode == 0:
                        st.success("? All models trained successfully!")
                        st.text(result.stdout)
                    else:
                        st.error(f"? Training failed: {result.stderr}")
                        
                except subprocess.TimeoutExpired:
                    st.error("? Training timed out. Please try again.")
                except Exception as e:
                    st.error(f"? Error during training: {str(e)}")
        
        # Show training status
        st.subheader("?? Model Status")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if os.path.exists('models/phishing_url_detector.pkl'):
                st.success("? Phishing Detection Model: Ready")
            else:
                st.warning("?? Phishing Detection Model: Not trained")
        
        with col2:
            if os.path.exists('models/threat_clustering_model.pkl'):
                st.success("? Threat Attribution Model: Ready")
            else:
                st.warning("?? Threat Attribution Model: Not trained")

if __name__ == "__main__":
    main()