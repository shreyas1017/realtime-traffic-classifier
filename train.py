import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import lightgbm as lgb
import joblib

def create_features(df):
    """Engineers features from raw packet data for each session."""
    print("Engineering features...")
    # Calculate inter-arrival times
    df_sorted = df.sort_values(by=['session_id', 'timestamp'])
    df_sorted['inter_arrival_time'] = df_sorted.groupby('session_id')['timestamp'].diff().fillna(0)

    # Aggregate features per session
    features = df_sorted.groupby('session_id').agg(
        # Volume features
        total_volume_bytes=('packet_size', 'sum'),
        avg_packet_size=('packet_size', 'mean'),
        std_packet_size=('packet_size', 'std'),
        
        # Timing features
        session_duration=('timestamp', lambda x: x.max() - x.min()),
        avg_inter_arrival_time=('inter_arrival_time', 'mean'),
        std_inter_arrival_time=('inter_arrival_time', 'std'),
        
        # Count features
        packet_count=('packet_size', 'count')
    ).reset_index()

    # Get the label for each session
    labels = df.groupby('session_id')['label'].first().reset_index()
    
    # Merge features and labels
    final_df = pd.merge(features, labels, on='session_id')
    final_df = final_df.fillna(0) # Handle potential NaNs if a session has only one packet
    
    print("✅ Features engineered successfully.")
    return final_df

def main():
    """Main function to train and evaluate the model."""
    # Load raw data
    try:
        raw_df = pd.read_csv('data/traffic_data_raw.csv')
    except FileNotFoundError:
        print("Error: Raw data not found. Please run data_generator.py first.")
        return

    # Create features
    featured_df = create_features(raw_df)
    
    # Define features (X) and target (y)
    X = featured_df.drop(['session_id', 'label'], axis=1)
    y = featured_df['label']
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Initialize and train the LightGBM model
    print("Training LightGBM model...")
    model = lgb.LGBMClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("✅ Model training complete.")
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Reel', 'Reel']))
    
    # Save the trained model
    model_path = 'model/traffic_classifier.joblib'
    joblib.dump(model, model_path)
    print(f"✅ Model saved to {model_path}")

if __name__ == "__main__":
    main()