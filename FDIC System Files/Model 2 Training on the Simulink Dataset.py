"""
Three-Stage Fault Diagnosis Framework: Classical ML Pipeline (Simulink Dataset)
Associated with: "A Three-Stage Fault Diagnosis Framework for Grid-Connected
Photovoltaic Systems: Machine versus Deep Learning Approaches"

This script trains all three stages of the Classical ML framework sequentially:
- Stage 1: Fault Detector (Bayesian Gaussian Mixture)
- Stage 2: Known-Fault Detector (Bayesian Gaussian Mixture)
- Stage 3: Known-Fault Classifier (SVM)
"""

import numpy as np
import os
from sklearn.mixture import BayesianGaussianMixture
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump

# ==========================================
# 0. DIRECTORY SETUP
# ==========================================
BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "Data", "Simulink")
MODELS_OUT_DIR = os.path.join(BASE_DIR, "Models", "Simulink")

os.makedirs(MODELS_OUT_DIR, exist_ok=True)

# ==========================================
# 1. DATA INGESTION & FILTERING
# ==========================================
print("[*] Loading preprocessed Simulink datasets...")
try:
    x_train = np.load(os.path.join(DATA_DIR, "x_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"), allow_pickle=True)

    x_valid = np.load(os.path.join(DATA_DIR, "x_valid.npy"))
    y_valid = np.load(os.path.join(DATA_DIR, "y_valid.npy"), allow_pickle=True)

    x_test = np.load(os.path.join(DATA_DIR, "x_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"), allow_pickle=True)
except FileNotFoundError as e:
    print(f"[!] Error loading data: {e}")
    print("[!] Ensure 'x_train.npy', 'y_train.npy', etc. are in the Data\\Simulink directory.")
    exit()

print("[*] Generating data splits for Stage 1 & Stage 2...")
# Normal vs Faulty subsets (0 represents 'No fault' in 1D Simulink encoding)
train_unfaulty_instances = x_train[y_train == 0]
train_faulty_instances = x_train[y_train != 0]

valid_unfaulty_instances = x_valid[y_valid == 0]
valid_faulty_instances = x_valid[y_valid != 0]

test_unfaulty_instances = x_test[y_test == 0]
test_faulty_instances = x_test[y_test != 0]

print("[*] Generating data splits for Stage 3...")
# Fault Classification subsets (4 known fault classes shifted from [1..4] to [0..3])
x_train_faulty_instances_s3 = x_train[y_train != 0]
y_train_faulty_instances_s3 = y_train[y_train != 0].reshape(-1, 1) - 1

x_valid_faulty_instances_s3 = x_valid[y_valid != 0]
y_valid_faulty_instances_s3 = y_valid[y_valid != 0].reshape(-1, 1) - 1

x_test_faulty_instances_s3 = x_test[y_test != 0]
y_test_faulty_instances_s3 = y_test[y_test != 0].reshape(-1, 1) - 1

# ==========================================
# 2. STAGE 1: FAULT DETECTOR (BGM)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 1: Training Fault Detector")
print("="*50)

# Matches Fault Detector (2).ipynb & Table 7 (n_components=10, n_init=4)
model_s1 = BayesianGaussianMixture(n_components=10, random_state=13, verbose=2, verbose_interval=10, n_init=4)

print(f"[*] Training Fault Detector on {len(train_unfaulty_instances)} normal instances...")
model_s1.fit(train_unfaulty_instances)

s1_model_path = os.path.join(MODELS_OUT_DIR, "Fault_Detector_BGM.joblib")
dump(model_s1, s1_model_path)
print(f"[*] Stage 1 model saved to {s1_model_path}")

# ==========================================
# 3. STAGE 2: KNOWN-FAULT DETECTOR (BGM)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 2: Training Known-Fault Detector")
print("="*50)

# Matches Known Fault Detector (1).ipynb & Table 7 (n_components=5, random_state=42, n_init=10)
model_s2 = BayesianGaussianMixture(n_components=5, random_state=42, verbose=2, n_init=10)

print(f"[*] Training Known-Fault Detector on {len(train_faulty_instances)} faulty instances...")
model_s2.fit(train_faulty_instances)

s2_model_path = os.path.join(MODELS_OUT_DIR, "Known_Fault_Detector_BGM.joblib")
dump(model_s2, s2_model_path)
print(f"[*] Stage 2 model saved to {s2_model_path}")

# ==========================================
# 4. STAGE 3: KNOWN-FAULT CLASSIFIER (SVM)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 3: Training Known-Fault Classifier")
print("="*50)

# Matches Known-Fault Classifier (2).ipynb & Table 7 (C=0.5, gamma=0.01)
model_s3 = Pipeline([
    ('scaler', StandardScaler()),
    ('SVM', SVC(kernel='rbf', C=0.5, gamma=0.01, probability=True))
])

print(f"[*] Training Known-Fault Classifier on {len(x_train_faulty_instances_s3)} known fault instances...")
model_s3.fit(x_train_faulty_instances_s3, y_train_faulty_instances_s3.ravel())

# Filename aligned with Models Testing Simulink.ipynb
s3_model_path = os.path.join(MODELS_OUT_DIR, "SVM_Known_Fault_Classifier.joblib")
dump(model_s3, s3_model_path)
print(f"[*] Stage 3 model saved to {s3_model_path}")

print("\n" + "="*50)
print("[*] All Model 2 (Classical ML) stages for the Simulink dataset trained and saved successfully.")
print("="*50)
