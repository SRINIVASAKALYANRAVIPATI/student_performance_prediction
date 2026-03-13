import pandas as pd
import os
import numpy as np
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import ADASYN
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

def train_and_save_model():
    print("Loading data...")
    data_path = "xAPI-Edu-Data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = pd.read_csv(data_path)

    print("Preprocessing data...")
    # Features requested by user
    selected_features = ['StudentAbsenceDays', 'VisITedResources', 'raisedhands']
    
    # We need to encode all categorical features that might be in selected features
    label_encoders = {}
    
    # Encode StudentAbsenceDays
    le_abs = LabelEncoder()
    df['StudentAbsenceDays'] = le_abs.fit_transform(df['StudentAbsenceDays'])
    label_encoders['StudentAbsenceDays'] = le_abs

    # Encode target
    target_le = LabelEncoder()
    df['Class'] = target_le.fit_transform(df['Class'])
    label_encoders['Class'] = target_le

    X = df[selected_features]
    y = df['Class']

    print("Handling imbalance with ADASYN...")
    adasyn = ADASYN(random_state=42)
    X_res, y_res = adasyn.fit_resample(X, y)

    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_res)

    print("Training models...")
    # 1. Decision Tree
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_scaled, y_res)
    
    # 2. KNN
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_scaled, y_res)
    
    # 3. Naive Bayes
    nb_model = GaussianNB()
    nb_model.fit(X_scaled, y_res)

    print("Saving artifacts...")
    joblib.dump(dt_model, 'dt_model.pkl')
    joblib.dump(knn_model, 'knn_model.pkl')
    joblib.dump(nb_model, 'nb_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    joblib.dump(selected_features, 'selected_features.pkl')

    print("Success! All models and artifacts saved.")

if __name__ == "__main__":
    train_and_save_model()
