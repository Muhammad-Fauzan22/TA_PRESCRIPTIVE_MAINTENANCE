"""
lstm_model.py

LSTM Model definition and training script.
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Config
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'data_with_features.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'model_weights')
EVAL_DIR = os.path.join(BASE_DIR, 'models', 'evaluation')

# Ensure dirs
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

class PrescriptiveLSTM:
    def __init__(self, lookback=96, n_features=11, n_classes=4):
        self.lookback = lookback
        self.n_features = n_features
        self.n_classes = n_classes
        self.model = self._build_model()
        
    def _build_model(self):
        model = Sequential()
        model.add(Input(shape=(self.lookback, self.n_features)))
        model.add(LSTM(64, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(32, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(16, activation='relu'))
        model.add(Dense(self.n_classes, activation='softmax'))
        
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
        checkpoint = ModelCheckpoint(
            os.path.join(MODEL_DIR, 'lstm_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
        early_stop = EarlyStopping(patience=5, restore_best_weights=True)
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[checkpoint, early_stop]
        )
        return history

def prepare_sequences(df, lookback=96, target_col='Fault_Label'):
    # Assumes df is scaled
    X, y = [], []
    data = df.drop(columns=[target_col, 'Timestamp'] if 'Timestamp' in df.columns else [target_col]).values
    target = df[target_col].values
    
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(target[i]) # Label at end of sequence
        
    return np.array(X), np.array(y)

def main():
    if not os.path.exists(DATA_PATH):
        print("Data not found.")
        return

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Needs scaled features. This should be handled in feature_engineering.py
    # Assuming 'df' here has scaled columns AND 'Fault_Label'
    # IF NOT, valid pipeline needs to merge label back.
    
    # RE-MERGE Label logic (Quick fix if feature engineering dropped it)
    # Ideally feature_engineering.py should preserve labels or we merge from raw
    
    # Prepare data
    feature_cols = [c for c in df.columns if c not in ['Timestamp', 'Fault_Label', 'Unnamed: 0']]
    print(f"Features: {len(feature_cols)}")
    
    X, y = prepare_sequences(df, lookback=96, target_col='Fault_Label')
    
    # Split
    # Time-based split: Train (70%), Val (15%), Test (15%)
    n = len(X)
    train_idx = int(n * 0.7)
    val_idx = int(n * 0.85)
    
    X_train, X_val, X_test = X[:train_idx], X[train_idx:val_idx], X[val_idx:]
    y_train, y_val, y_test = y[:train_idx], y[train_idx:val_idx], y[val_idx:]
    
    print(f"Train shape: {X_train.shape}")
    
    # Train
    model_wrapper = PrescriptiveLSTM(lookback=96, n_features=X_train.shape[2])
    history = model_wrapper.train(X_train, y_train, X_val, y_val)
    
    # Evaluate
    y_pred = np.argmax(model_wrapper.model.predict(X_test), axis=1)
    
    print(classification_report(y_test, y_pred))
    
    # Save Report
    with open(os.path.join(EVAL_DIR, 'classification_report.txt'), 'w') as f:
        f.write(classification_report(y_test, y_pred))
        
    # Valid Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d')
    plt.savefig(os.path.join(EVAL_DIR, 'confusion_matrix.png'))
    
    print("Training Complete.")

if __name__ == "__main__":
    main()
