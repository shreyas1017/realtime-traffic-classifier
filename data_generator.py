import pandas as pd
import numpy as np
import time

def generate_session_data(session_id, label):
    """Generates a single session of packet data."""
    packets = []
    current_time = time.time()
    
    # Reel Traffic Simulation (bursty, larger packets)
    if label == 1:
        num_packets = np.random.randint(150, 300)
        for _ in range(num_packets):
            # Simulate buffering burst
            if np.random.rand() > 0.3:
                inter_arrival_time = np.random.uniform(0.001, 0.02) # Short time between packets in a burst
            else:
                inter_arrival_time = np.random.uniform(0.5, 1.5) # Longer pause between bursts
            
            packet_size = np.random.normal(1300, 150) # Larger, more consistent packet sizes
            current_time += inter_arrival_time
            packets.append([session_id, current_time, max(100, packet_size), label])

    # Non-Reel Traffic Simulation (sporadic, smaller packets)
    else:
        num_packets = np.random.randint(50, 150)
        for _ in range(num_packets):
            inter_arrival_time = np.random.exponential(0.1) # Random intervals for scrolling
            packet_size = np.random.uniform(60, 800) # Highly variable packet sizes (text, small images)
            current_time += inter_arrival_time
            packets.append([session_id, current_time, packet_size, label])
            
    return packets

def main():
    """Main function to generate and save the dataset."""
    print("Generating synthetic network traffic data...")
    all_packets = []
    num_sessions = 500 # Generate 250 of each type

    for i in range(num_sessions):
        # Alternate between reel and non-reel to create a balanced dataset
        label = 1 if i % 2 == 0 else 0
        session_id = i
        all_packets.extend(generate_session_data(session_id, label))
        
    df = pd.DataFrame(all_packets, columns=['session_id', 'timestamp', 'packet_size', 'label'])
    
    # Shuffle the sessions to mix them up
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Save to CSV
    output_path = 'data/traffic_data_raw.csv'
    df.to_csv(output_path, index=False)
    print(f"✅ Data generated successfully and saved to {output_path}")

if __name__ == "__main__":
    main()