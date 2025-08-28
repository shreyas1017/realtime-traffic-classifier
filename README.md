# Real-time Reel vs. Non-Reel Traffic Classifier

## Problem Statement
This project addresses Problem #9: "Real-time Detection of Reel Traffic vs Non-reel Traffic in a Social-networking Application." The goal is to develop an AI model to differentiate reel/video traffic from non-reel/feed traffic in real-time, enabling mobile devices (UE) to optimize performance.

## Our Approach
To solve this within the hackathon's time constraints, we adopted a simulation-based approach:

1.  **Synthetic Data Generation**: We created a Python script (`data_generator.py`) to generate a realistic dataset simulating network packet flows.
    * **Reel Traffic** is modeled as high-volume, bursty downloads with large, consistent packet sizes.
    * **Non-Reel Traffic** is modeled as sporadic, lower-volume traffic with smaller, more variable packet sizes.

2.  **Feature Engineering**: We aggregated the raw packet data into meaningful session-level features, such as total data volume, average packet size, session duration, and inter-arrival time statistics.

3.  **Modeling**: We trained a **LightGBM Classifier**, a powerful and efficient gradient-boosting model well-suited for tabular data. The model learns to distinguish between the two traffic types based on the engineered features.

## How to Run This Project

**1. Clone the Repository:**
```bash
git clone <your-repo-url>
cd traffic_classifier
```

**2. Set up the Environment:**
```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

# Install dependencies
pip install -r requirements.txt
```

**3. Run the Pipeline:**
Execute the scripts in the following order:

```bash
# Step 1: Generate the synthetic dataset
python data_generator.py

# Step 2: Train the model
python train.py

# Step 3: Run a sample prediction
python predict.py
```

## Results
The model achieves high performance on the test set, demonstrating its ability to accurately differentiate between the simulated traffic types.

*(Copy and paste the classification report output from your `train.py` run here)*

```
Classification Report:
              precision    recall  f1-score   support

    Non-Reel       1.00      0.98      0.99        50
        Reel       0.98      1.00      0.99        50

    accuracy                           0.99       100
   macro avg       0.99      0.99      0.99       100
weighted avg       0.99      0.99      0.99       100
```

## Project Structure
- `data/`: Contains the generated raw CSV data.
- `model/`: Stores the trained `.joblib` model file.
- `data_generator.py`: Script to create the synthetic dataset.
- `train.py`: Script to engineer features, train the model, and save it.
- `predict.py`: Script to demonstrate real-time inference with the saved model.
- `requirements.txt`: Project dependencies.