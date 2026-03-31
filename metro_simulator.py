# delhi metro route simulator
# graph based route finding using dijstra's algo
# covers blue line, blue branch, magenta line

import csv
import heapq
from collections import defaultdict
import os

try:
    import joblib
    import pandas as pd
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Global ML models
MODELS = {}
ENCODERS = {}

def load_ml_models():
    if not ML_AVAILABLE:
        return False
    if MODELS: # Already loaded
        return True
    try:
        MODELS['travel'] = joblib.load('travel_time_model.joblib')
        MODELS['crowd'] = joblib.load('crowd_density_model.joblib')
        MODELS['delay'] = joblib.load('delay_prediction_model.joblib')
        global ENCODERS
        ENCODERS = joblib.load('label_encoders.joblib')
        return True
    except FileNotFoundError:
        return False


# constansts

DATASET_FILE = "metro_dataset.csv"
INTERCHANGE_DELAY = 5       # minutes to switch platforms

FIRST_TRAIN = 6 * 60        # 6:00 AM
LAST_TRAIN = 23 * 60        # 11:00 PM

PEAK_FREQ = 4               # train gap during peak hours (minutes)
OFFPEAK_FREQ = 8            # train gap during off-peak hours

# Peak hour windows: (start, end) in minutes from midnight
PEAK_WINDOWS = [
    (8 * 60, 10 * 60),      # 8:00 AM - 10:00 AM
    (17 * 60, 19 * 60),     # 5:00 PM - 7:00 PM
]


# loading data from csv

def load_dataset(filepath=DATASET_FILE):
    """
    Read metro connections from CSV file.
    Each row: line, station, next_station, time
    Returns list of connection dictionaries.
    """
    connections = []
    try:
        with open(filepath, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                connections.append({
                    'line': row['line'].strip(),
                    'station': row['station'].strip(),
                    'next_station': row['next_station'].strip(),
                    'time': int(row['time'].strip())
                })
    except FileNotFoundError:
        print(f"Error: '{filepath}' not found.")
        print("Make sure metro_dataset.csv is in the same folder.")
        exit(1)
    except Exception as e:
        print(f"Error reading dataset: {e}")
        exit(1)
    return connections


# graph construction logic

def build_graph(connections):
    """
    Build adjacency list from connections.
    graph[station] = [(neighbor, travel_time, line_name), ...]
    All edges are bidirectional.
    """
    graph = defaultdict(list)
    for conn in connections:
        stn = conn['station']
        nxt = conn['next_station']
        t = conn['time']
        line = conn['line']
        # add edge in both directions
        graph[stn].append((nxt, t, line))
        graph[nxt].append((stn, t, line))
    return dict(graph)


def get_all_stations(graph):
    """Return sorted list of all station names."""
    return sorted(graph.keys())


def get_station_lines(connections):
    """Map each station to the set of metro lines it belongs to."""
    mapping = defaultdict(set)
    for conn in connections:
        mapping[conn['station']].add(conn['line'])
        mapping[conn['next_station']].add(conn['line'])
    return dict(mapping)


# main dijkstra algo

def find_shortest_route(graph, source, destination):
    """
    Dijkstra's algorithm to find shortest path.

    State tracked: (station, current_line)
    Line changes at interchange stations add INTERCHANGE_DELAY.

    Returns:
        (total_time, path) where path = [(station, line), ...]
        or (None, None) if no route exists.
    """
    if source not in graph or destination not in graph:
        return None, None

    # priority queu: (cost, tiebreaker, station, current_line, path)
    counter = 0
    heap = [(0, counter, source, None, [(source, None)])]
    visited = set()

    while heap:
        cost, _, station, curr_line, path = heapq.heappop(heap)

        state = (station, curr_line)
        if state in visited:
            continue
        visited.add(state)

        # reached destination
        if station == destination:
            return cost, path

        # expolre all neighbours
        for neighbor, travel_time, edge_line in graph.get(station, []):
            # switching lines costs extra time
            if curr_line is not None and curr_line != edge_line:
                new_cost = cost + travel_time + INTERCHANGE_DELAY
            else:
                new_cost = cost + travel_time

            if (neighbor, edge_line) not in visited:
                counter += 1
                new_path = path + [(neighbor, edge_line)]
                heapq.heappush(heap, (new_cost, counter, neighbor, edge_line, new_path))

    return None, None


# ml utility funcs

def is_interchange(station, station_lines):
    return len(station_lines.get(station, set())) > 1

def run_ml_predictions(source, destination, departure_time, path, base_time, all_stations, station_lines):
    """Run all 3 ML models to get actual travel time, crowd at source/dest and delay risk."""
    if not load_ml_models():
        return None
        
    hour = departure_time // 60
    import datetime
    day_of_week = datetime.datetime.today().weekday()
    is_weekend = 1 if day_of_week >= 5 else 0
    
    is_peak = 1 if (8 <= hour <= 10) or (17 <= hour <= 20) else 0
    if is_weekend:
        is_peak = 0
        
    num_stations = len(path)
    
    lines_used = set()
    for _, l in path:
        if l: lines_used.add(l)
    num_interchanges = max(0, len(lines_used) - 1)
    
    main_line = path[1][1] if len(path) > 1 and path[1][1] else list(station_lines.get(source, set()))[0]
    
    try:
        # 1. Travel Time Prediction
        encoded_line = ENCODERS['line'].transform([main_line])[0] if main_line in ENCODERS['line'].classes_ else -1
        input_travel = pd.DataFrame([{
            'hour': hour,
            'day_of_week': day_of_week,
            'is_peak': is_peak,
            'is_weekend': is_weekend,
            'base_travel_time': base_time,
            'num_stations': num_stations,
            'num_interchanges': num_interchanges,
            'line_encoded': encoded_line
        }])
        actual_time = max(base_time, int(MODELS['travel'].predict(input_travel)[0]))
        
        # 2. Crowd Prediction
        def predict_crowd(stn):
            encoded_stn = ENCODERS['station'].transform([stn])[0] if stn in ENCODERS['station'].classes_ else -1
            is_int = 1 if is_interchange(stn, station_lines) else 0
            
            input_crowd = pd.DataFrame([{
                'station_encoded': encoded_stn,
                'line_encoded': encoded_line,
                'hour': hour,
                'is_peak': is_peak,
                'is_weekend': is_weekend,
                'is_interchange_station': is_int
            }])
            c_pred = MODELS['crowd'].predict(input_crowd)[0]
            return ENCODERS['crowd_level'].inverse_transform([c_pred])[0]
            
        src_crowd = predict_crowd(source)
        dst_crowd = predict_crowd(destination)
        
        # 3. Delay Prediction
        src_crowd_enc = ENCODERS['crowd_level'].transform([src_crowd])[0]
        has_interchange = 1 if num_interchanges > 0 else 0
        
        input_delay = pd.DataFrame([{
            'hour': hour,
            'is_peak': is_peak,
            'is_weekend': is_weekend,
            'crowd_level_encoded': src_crowd_enc,
            'is_interchange_station': has_interchange
        }])
        d_pred = MODELS['delay'].predict(input_delay)[0]
        delay_cat = ENCODERS['delay_category'].inverse_transform([d_pred])[0]
        
        return {
            'actual_time': actual_time,
            'src_crowd': src_crowd,
            'dst_crowd': dst_crowd,
            'delay': delay_cat
        }
    except Exception as e:
        return None

# time utils

def time_to_minutes(time_str):
    """Convert 'HH:MM' to total minutes from midnight."""
    parts = time_str.strip().split(':')
    if len(parts) != 2:
        raise ValueError(f"Invalid time format: '{time_str}'. Use HH:MM.")
    hours = int(parts[0])
    mins = int(parts[1])
    if not (0 <= hours <= 23 and 0 <= mins <= 59):
        raise ValueError(f"Time out of range: '{time_str}'.")
    return hours * 60 + mins


def minutes_to_time(total):
    """Convert minutes from midnight to 'HH:MM' string."""
    h = total // 60
    m = total % 60
    return f"{h:02d}:{m:02d}"


def is_peak_hour(time_mins):
    """Check if given time (in minutes) falls in peak hours."""
    for start, end in PEAK_WINDOWS:
        if start <= time_mins < end:
            return True
    return False


def next_train_departure(current_time):
    """
    Find the next train departure time from current_time.
    Returns time in minutes, or None if no trains left today.
    """
    if current_time >= LAST_TRAIN:
        return None

    if current_time < FIRST_TRAIN:
        return FIRST_TRAIN

    # walk through the schedule starting from first train
    t = FIRST_TRAIN
    while t <= LAST_TRAIN:
        if t >= current_time:
            return t
        if is_peak_hour(t):
            t += PEAK_FREQ
        else:
            t += OFFPEAK_FREQ

    return None


# select station from list

def select_station_from_list(prompt, all_stations):
    """
    Display all stations in a numbered list (3-column layout) and let the user pick one by number.
    """
    print(f"\n  === Select {prompt} ===")
    
    num_cols = 3
    num_rows = (len(all_stations) + num_cols - 1) // num_cols
    
    for row in range(num_rows):
        line = ""
        for col in range(num_cols):
            idx = col * num_rows + row
            if idx < len(all_stations):
                # Truncate and pad for neat formatting
                name = all_stations[idx]
                if len(name) > 23:
                    name = name[:20] + "..."
                line += f"  {idx + 1:2d}. {name:<25}"
        print(line)
        
    while True:
        try:
            choice = input(f"\n  Enter number for {prompt} (or 'q' to quit): ").strip()
            if choice.lower() == 'q':
                return None
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(all_stations):
                selected = all_stations[choice_idx]
                print(f"  -> Selected: {selected}")
                return selected
            else:
                print("  Invalid number. Please try again.")
        except ValueError:
            print("  Please enter a valid number.")

# route display stuff

def display_route(path, total_travel, departure):
    """
    Format and print the complete route with line info,
    interchanges highlighted, and timing details.
    """
    if not path or len(path) < 2:
        return

    arrival = departure + total_travel

    # group stations into segments by line
    segments = []
    seg = {'line': path[1][1], 'stations': [path[0][0]]}

    for i in range(1, len(path)):
        stn, line = path[i]
        if line == seg['line']:
            seg['stations'].append(stn)
        else:
            segments.append(seg)
            seg = {'line': line, 'stations': [stn]}
    segments.append(seg)

    # identify interchange stations
    interchange_set = set()
    for i in range(len(segments) - 1):
        interchange_set.add(segments[i]['stations'][-1])

    num_interchanges = len(segments) - 1
    total_stations = sum(len(s['stations']) for s in segments)

    # --- print output ---
    print()
    print("=" * 55)
    print("           OPTIMAL ROUTE FOUND")
    print("=" * 55)
    print()
    print(f"  From        : {path[0][0]}")
    print(f"  To          : {path[-1][0]}")
    print()
    print(f"  Departure   : {minutes_to_time(departure)}")
    print(f"  Arrival     : {minutes_to_time(arrival)}")
    print(f"  Travel Time : {total_travel} minutes")
    print(f"  Stations    : {total_stations}")
    print(f"  Interchanges: {num_interchanges}")
    print()
    print("-" * 55)
    print("  ROUTE DETAILS (Station by Station)")
    print("-" * 55)

    station_num = 1
    for seg_idx, seg in enumerate(segments):
        print()
        print(f"  [ {seg['line']} Line ]")
        print(f"  {'.' * 40}")

        for stn in seg['stations']:
            tag = ""
            if stn in interchange_set:
                tag = "  << INTERCHANGE >>"
            print(f"    {station_num:2d}. {stn}{tag}")
            station_num += 1

    # show interchange summary
    if num_interchanges > 0:
        print()
        print("-" * 55)
        print("  INTERCHANGE DETAILS")
        print("-" * 55)
        for i in range(len(segments) - 1):
            stn = segments[i]['stations'][-1]
            from_line = segments[i]['line']
            to_line = segments[i + 1]['line']
            print(f"    At {stn}: {from_line} -> {to_line} (+{INTERCHANGE_DELAY} min)")

    print()
    print("=" * 55)


# main program start here

def main():
    """Entry point: load data, get input, find and display route."""

    # load dataset and build graph
    connections = load_dataset()
    graph = build_graph(connections)
    station_lines = get_station_lines(connections)
    all_stations = get_all_stations(graph)

    print()
    print("=" * 55)
    print("         DELHI METRO ROUTE SIMULATOR")
    print("      Blue  |  Blue Branch  |  Magenta")
    print("     (Dijkstra's Shortest Path Algorithm)")
    print("=" * 55)
    print()

    # --- source station ---
    source = select_station_from_list("Source Station", all_stations)
    if not source:
        return

    # show which lines this station is on
    src_lines = station_lines.get(source, set())
    print(f"     Lines: {', '.join(sorted(src_lines))}")

    # --- destination station ---
    destination = select_station_from_list("Destination Station", all_stations)
    if not destination:
        return

    dst_lines = station_lines.get(destination, set())
    print(f"     Lines: {', '.join(sorted(dst_lines))}")

    # same station check
    if source == destination:
        print("\n  Source and destination are the same station!")
        return

    # --- current time ---
    time_input = input("  Current Time (HH:MM) : ").strip()
    try:
        current_mins = time_to_minutes(time_input)
    except ValueError as e:
        print(f"\n  {e}")
        return

    # --- train availability ---
    departure = next_train_departure(current_mins)
    if departure is None:
        print("\n  No more trains today. Metro runs 06:00 - 23:00.")
        return

    waiting = departure - current_mins

    # --- find route using Dijkstra ---
    total_time, path = find_shortest_route(graph, source, destination)

    if path is None:
        print(f"\n  No route found between {source} and {destination}.")
        return

    # --- ML Predictions ---
    ml_results = run_ml_predictions(source, destination, departure, path, total_time, all_stations, station_lines)

    # --- display results ---
    display_route(path, total_time, departure)

    if ml_results:
        print()
        print("=" * 55)
        print("           🚇 AI/ML PREDICTIONS")
        print("=" * 55)
        print()
        print(f"  🧠 Travel Time Model   : Predicted {ml_results['actual_time']} mins (Base: {total_time} mins)")
        
        delay_color = "🔴" if "Moderate" in ml_results['delay'] else ("🟡" if "Minor" in ml_results['delay'] else "🟢")
        print(f"  ⚠️ Delay Prediction    : {delay_color} {ml_results['delay']}")
        
        c1 = "🔴" if ml_results['src_crowd'] == "High" else ("🟡" if ml_results['src_crowd'] == "Medium" else "🟢")
        c2 = "🔴" if ml_results['dst_crowd'] == "High" else ("🟡" if ml_results['dst_crowd'] == "Medium" else "🟢")
        print(f"  🧍 Crowd at Source     : {c1} {ml_results['src_crowd']}")
        print(f"  🧍 Crowd at Destination: {c2} {ml_results['dst_crowd']}")
        print()
        print("=" * 55)

    # waiting time info
    if waiting > 0:
        print(f"  Waiting for train : {waiting} minutes")
        print(f"  Total (with wait) : {total_time + waiting} minutes")
        print()

    # lines used
    lines_used = []
    for _, line in path:
        if line is not None and line not in lines_used:
            lines_used.append(line)
    if len(lines_used) > 1:
        print(f"  Route: {' --> '.join(lines_used)}")
        print()


if __name__ == "__main__":
    main()
