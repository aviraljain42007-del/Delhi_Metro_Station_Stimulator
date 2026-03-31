import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def prepare_data(filepath="metro_ml_data.csv"):
    df = pd.read_csv(filepath)
    
    # need labl endocing for cat variables
    encoders = {}
    
    cat_cols = ['station', 'line', 'crowd_level', 'delay_category']
    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col])
        encoders[col] = le
        
    return df, encoders

def train_travel_time_model(df):
    print("--- Training Travel Time Prediction Model (Random Forest Regressor) ---")
    
    # feature impacting travel tym
    features = ['hour', 'day_of_week', 'is_peak', 'is_weekend', 'base_travel_time', 
                'num_stations', 'num_interchanges', 'line_encoded']
    target = 'actual_travel_time'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    print(f"R2 Score: {r2_score(y_test, predictions):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f} minutes")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.2f} minutes\n")
    
    joblib.dump(model, 'travel_time_model.joblib')
    return model

def train_crowd_model(df):
    print("--- Training Crowd Density Model (Random Forest Classifier) ---")
    
    # features for crowd
    features = ['station_encoded', 'line_encoded', 'hour', 'is_peak', 'is_weekend', 'is_interchange_station']
    target = 'crowd_level_encoded'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("Classification Report:\n", classification_report(y_test, predictions))
    
    joblib.dump(model, 'crowd_density_model.joblib')
    return model

def train_delay_model(df):
    print("--- Training Delay Prediction Model (Decision Tree Classifier) ---")
    
    features = ['hour', 'is_peak', 'is_weekend', 'crowd_level_encoded', 'is_interchange_station']
    target = 'delay_category_encoded'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # use tree to stop overfiting
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("Classification Report:\n", classification_report(y_test, predictions))
    
    joblib.dump(model, 'delay_prediction_model.joblib')
    return model

def main():
    print("Loading data...")
    df, encoders = prepare_data()
    
    # saving encoders to use later in simulater
    joblib.dump(encoders, 'label_encoders.joblib')
    print("Label encoders saved.")
    print()
    
    train_travel_time_model(df)
    train_crowd_model(df)
    train_delay_model(df)
    
    print("All models trained and saved successfully.")

if __name__ == "__main__":
    main()
