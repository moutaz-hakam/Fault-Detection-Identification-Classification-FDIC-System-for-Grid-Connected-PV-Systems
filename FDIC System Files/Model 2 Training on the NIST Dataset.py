"""
Three-Stage Fault Diagnosis Framework: Classical ML Pipeline (NIST Dataset)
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
DATA_DIR = os.path.join(BASE_DIR, "Data", "NIST")
MODELS_OUT_DIR = os.path.join(BASE_DIR, "Models", "NIST")

os.makedirs(MODELS_OUT_DIR, exist_ok=True)

# ==========================================
# 1. DATA INGESTION & FILTERING
# ==========================================
print("[*] Loading preprocessed NIST datasets...")
x_train = np.load(os.path.join(DATA_DIR, "x_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

x_valid = np.load(os.path.join(DATA_DIR, "x_valid.npy"))
y_valid = np.load(os.path.join(DATA_DIR, "y_valid.npy"))

x_test = np.load(os.path.join(DATA_DIR, "x_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

print("[*] Generating data splits for Stage 1 & Stage 2...")
# Normal vs Faulty subsets (Used in Stage 1 & 2)
train_unfaulty_instances = x_train[y_train[:, 0] == 1]
train_faulty_instances = x_train[y_train[:, 0] != 1]

valid_unfaulty_instances = x_valid[y_valid[:, 0] == 1]
valid_faulty_instances = x_valid[y_valid[:, 0] != 1]

test_unfaulty_instances = x_test[y_test[:, 0] == 1]
test_faulty_instances = x_test[y_test[:, 0] != 1]

print("[*] Generating data splits for Stage 3...")
# Fault Classification subsets (3-class y_train: 0=No fault, 1=Latching, 2=Voltage)
train_fault_filter = y_train[:, 0] != 1
valid_fault_filter = y_valid[:, 0] != 1
test_fault_filter = y_test[:, 0] != 1

x_train_faulty_instances_s3 = x_train[train_fault_filter]
y_train_faulty_instances_s3 = np.argmax(y_train[train_fault_filter][:, [1, 2]], axis=1).astype(np.float32).reshape(-1, 1)

x_valid_faulty_instances_s3 = x_valid[valid_fault_filter]
y_valid_faulty_instances_s3 = np.argmax(y_valid[valid_fault_filter][:, [1, 2]], axis=1).astype(np.float32).reshape(-1, 1)

x_test_faulty_instances_s3 = x_test[test_fault_filter]
y_test_faulty_instances_s3 = np.argmax(y_test[test_fault_filter][:, [1, 2]], axis=1).astype(np.float32).reshape(-1, 1)

# ==========================================
# 2. STAGE 1: FAULT DETECTOR (BGM)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 1: Training Fault Detector")
print("="*50)

# Creating the Bayesian Gaussian Mixture Model for Stage 1 (Matches Fault Detector (4).ipynb)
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

# Creating the Bayesian Gaussian Mixture Model for Stage 2 (Matches Known Fault Detector (2).ipynb)
model_s2 = BayesianGaussianMixture(n_components=5, random_state=13, verbose=2, n_init=10)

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

# Creating the Support Vector Machine Pipeline for Stage 3 (Matches Known-Fault Classifier (4).ipynb)
model_s3 = Pipeline([
    ('scaler', StandardScaler()),
    ('SVM', SVC(kernel='rbf', C=0.5, gamma=0.01, probability=True))
])

print(f"[*] Training Known-Fault Classifier on {len(x_train_faulty_instances_s3)} known fault instances...")
model_s3.fit(x_train_faulty_instances_s3, y_train_faulty_instances_s3.ravel())

s3_model_path = os.path.join(MODELS_OUT_DIR, "SVM_Known_Fault_Classifier.joblib")
dump(model_s3, s3_model_path)
print(f"[*] Stage 3 model saved to {s3_model_path}")

print("\n" + "="*50)
print("[*] All Model 2 (Classical ML) stages trained and saved successfully.")
print("="*50)
