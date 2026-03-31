import csv
import random
import pandas as pd
import numpy as np

# load original dataset to get stations
def load_base_data(filepath="metro_dataset.csv"):
    connections = []
    lines = set()
    stations = set()
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            line = row['line'].strip()
            stn = row['station'].strip()
            nxt = row['next_station'].strip()
            connections.append({
                'line': line,
                'station': stn,
                'next_station': nxt,
                'time': int(row['time'].strip())
            })
            lines.add(line)
            stations.add(stn)
            stations.add(nxt)
    return connections, list(stations), list(lines)

def generate_synthetic_data(num_samples=5000):
    connections, stations, lines = load_base_data()
    
    data = []
    
    # hub statons usually more crowed
    hubs = ["Rajiv Chowk", "Kashmere Gate", "Hauz Khas", "Janakpuri West", 
            "Botanical Garden", "Yamuna Bank", "Mandi House"]
    
    for _ in range(num_samples):
        # pick a random start station n line
        stn = random.choice(stations)
        line = random.choice(lines)
        
        hour = random.randint(6, 23) # metro operation hrs
        day_of_week = random.randint(0, 6) # 0=Mon, 6=Sun
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Peak hours: 8-10 AM, 5-8 PM
        is_peak = 1 if (8 <= hour <= 10) or (17 <= hour <= 20) else 0
        if is_weekend:
            is_peak = 0 # less peaks on weekend
            
        # Route characteristics (simulated)
        base_travel_time = random.randint(5, 90)
        num_interchanges = 0
        if base_travel_time > 20:
             num_interchanges = random.choices([0, 1, 2, 3], weights=[30, 40, 20, 10])[0]
        num_stations = max(1, base_travel_time // 3 + random.randint(-2, 2))
        
        is_interchange_station = 1 if stn in hubs else 0
        
        # Crowd Level (Low, Medium, High)
        # drive by peak hr, weekend and hub
        crowd_score = is_peak * 3 + is_interchange_station * 2 - is_weekend * 1.5 + random.uniform(-1, 1)
        if crowd_score > 3.5:
            crowd_level = "High"
        elif crowd_score > 1.5:
            crowd_level = "Medium"
        else:
            crowd_level = "Low"
            
        # delay genrator
        # higher prob during peak n high crowd
        delay_prob = 0.05 + is_peak * 0.15 + (1 if crowd_level == "High" else 0) * 0.1
        delay_roll = random.random()
        
        delay_minutes = 0
        if delay_roll < delay_prob:
            minor_prob = 0.7  # 70% minor delay
            if random.random() < minor_prob:
                delay_category = "Minor Delay"
                delay_minutes = random.uniform(2, 5)
            else:
                delay_category = "Moderate Delay"
                delay_minutes = random.uniform(5, 15)
        else:
            delay_category = "No Delay"
            
        # actual travle time
        noise = random.uniform(0, 2 + is_peak*3) # inherent variaton
        actual_travel_time = max(0, int(base_travel_time + (num_interchanges * 5) + delay_minutes + noise))
            
        data.append({
            'station': stn,
            'line': line,
            'hour': hour,
            'day_of_week': day_of_week,
            'is_peak': is_peak,
            'is_weekend': is_weekend,
            'base_travel_time': base_travel_time,
            'num_stations': num_stations,
            'num_interchanges': num_interchanges,
            'is_interchange_station': is_interchange_station,
            'crowd_level': crowd_level,
            'delay_category': delay_category,
            'actual_travel_time': actual_travel_time
        })
        
    df = pd.DataFrame(data)
    # structre for stations if needed
    df.to_csv("metro_ml_data.csv", index=False)
    print(f"Generated {num_samples} samples in metro_ml_data.csv")
    print(df.head())

if __name__ == "__main__":
    np.random.seed(42)
    random.seed(42)
    generate_synthetic_data()
