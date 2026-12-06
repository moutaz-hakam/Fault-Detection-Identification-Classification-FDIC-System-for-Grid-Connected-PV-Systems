"""
Simulink Photovoltaic Dataset Preprocessing & Synthetic Fault Injection
Associated with: "A Three-Stage Fault Diagnosis Framework for Grid-Connected
Photovoltaic Systems: Machine versus Deep Learning Approaches"

This script performs data extraction, cleaning, concatenation, multi-sensor
synthetic fault injection (for Stage 2 unknown fault identification), label
encoding, and stratified splitting for the synthetic dataset generated via MATLAB/Simulink.
"""

import numpy as np
import pandas as pd
import os
import random
import time
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils import shuffle
import tensorflow as tf

# ==========================================
# 0. CONFIGURATION & SETUP
# ==========================================
# Ensure reproducible randomized fault generation and splitting
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

pd.set_option('display.max_columns', 99)

# Define directories (aligned with Model 1, Model 2, and Models Testing Simulink)
BASE_DIR = os.getcwd()
SIMULINK_DATA_DIR = os.path.join(BASE_DIR, "Data", "Simulink")
MODELS_OUT_DIR = os.path.join(BASE_DIR, "Models", "Simulink")

os.makedirs(SIMULINK_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_OUT_DIR, exist_ok=True)

# ==========================================
# 1. SYNTHETIC UNKNOWN FAULT INJECTION (STAGE 2)
# ==========================================
print("[*] ==========================================")
print("[*] Initiating Synthetic Unknown Fault Injection")
print("[*] ==========================================")
start_time = time.time()

# Load Healthy Data specifically for fault synthesis
healthy_data_path = os.path.join(SIMULINK_DATA_DIR, 'HealthyData.xlsx')
print(f"[*] Loading {healthy_data_path} across all 12 sheets...")

# Read all 12 sheets and concatenate
healthy_raw = pd.read_excel(healthy_data_path, sheet_name=list(range(12)))
HealthyData = pd.concat([healthy_raw[key] for key in healthy_raw.keys()], axis=0, ignore_index=True)

src = HealthyData.copy(deep=True)

# Define sensor columns (exclude timestamp)
sensor_cols = [c for c in src.columns if c.lower() not in ['timestamp']]
src[sensor_cols] = src[sensor_cols].apply(pd.to_numeric, errors='coerce').astype(float)

# Precompute mean and std
arr = src[sensor_cols].to_numpy(dtype=float)
sensor_stats = pd.DataFrame({'mean': arr.mean(axis=0), 'std': arr.std(axis=0, ddof=1)}, index=sensor_cols)

n_faults = 100
fault_indices = np.random.choice(src.index, size=n_faults, replace=False)
faulty_rows = []

print(f"[*] Injecting multi-sensor faults into {n_faults} random samples...")
for count, idx in enumerate(fault_indices, start=1):
    row = src.loc[idx].to_dict()

    # Decide how many sensors fail (1-3)
    n_sensors_failed = random.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
    sensors = random.sample(sensor_cols, n_sensors_failed)

    fault_labels = []
    for sensor in sensors:
        fault_kind = random.choice(['zero', 'nonsense'])

        if fault_kind == 'zero':
            row[sensor] = 0.0
            fault_labels.append(f'{sensor}_zero')
        else:
            mean_val = sensor_stats.at[sensor, 'mean']
            std_val  = sensor_stats.at[sensor, 'std']
            deviation = random.uniform(40, 100)
            new_val = mean_val + random.choice([-1, 1]) * std_val * deviation
            row[sensor] = float(new_val)
            fault_labels.append(f'{sensor}_nonsense')

    row['fault_type'] = '+'.join(fault_labels)
    row['label'] = 'faulty'
    faulty_rows.append(row)

faulty_only = pd.DataFrame(faulty_rows)

# Clean and format the faulty dataset
cols = list(src.columns) + ['fault_type', 'label']
cols = [c for c in cols if c in faulty_only.columns]
faulty_only = faulty_only[cols]

# Save intermediate CSV
faulty_csv_path = os.path.join(SIMULINK_DATA_DIR, 'synthetic_sensor_faults_PV_exact_n.csv')
faulty_only.to_csv(faulty_csv_path, index=False)
print(f"[*] Saved raw synthetic faults to {faulty_csv_path}")

# Flatten weird MATLAB dict-like cells and convert to pure NumPy
def flatten_cell(value):
    """Extract scalar value from MATLAB/Simulink dict-like cell anomalies."""
    if isinstance(value, dict):
        return np.nan if len(value) == 0 else list(value.values())[0]
    elif isinstance(value, (list, tuple, np.ndarray)):
        return value[0] if len(value) == 1 else np.nan
    else:
        return value

faulty_only_fixed = faulty_only.map(flatten_cell)
for col in faulty_only_fixed.columns:
    faulty_only_fixed[col] = pd.to_numeric(faulty_only_fixed[col], errors='ignore')

# Drop metadata to match target shape (30 features)
faulty_only_fixed.drop(columns=['fault_type', 'label', 'TIMESTAMP'], inplace=True, errors='ignore')

unknown_faults_np = faulty_only_fixed.to_numpy(dtype=np.float32)
np.save(os.path.join(SIMULINK_DATA_DIR, "unknown_faults.npy"), unknown_faults_np)

print(f"[*] Exported `unknown_faults.npy` shape: {unknown_faults_np.shape}")
print(f"[*] Fault Injection complete in {time.time() - start_time:.2f} seconds.\n")

# ==========================================
# 2. STANDARD DATA EXTRACTION & CLEANING
# ==========================================
print("[*] ==========================================")
print("[*] Consolidating Full Dataset for Classification")
print("[*] ==========================================")

# Prepare HealthyData
HealthyData.drop(columns=['TIMESTAMP'], inplace=True, errors='ignore')
HealthyData.dropna(axis=0, inplace=True)
HealthyData.reset_index(drop=True, inplace=True)
HealthyData['Status'] = 'No fault'

# Load FaultyData.xlsx with exact original sheets and fault class names
faulty_data_path = os.path.join(SIMULINK_DATA_DIR, 'FaultyData.xlsx')
print(f"[*] Loading {faulty_data_path} across fault scenario sheets...")

fault_sheet_map = {
    'Open-circuit fault': ['Feb 4', 'May 17', 'Aug 18', 'Nov 11'],
    'Short-circuit fault': ['Jan 29', '25 Apr', '14 Jul', '31 Oct'],
    'Partial-Shading fault': ['24 Mar', '22 Jun', '19 Sep', '25 Dec'],
    'Grid fault': ['28 Feb', '15 May', '1 Aug', '8 Nov'],
}

fault_frames = []
for status_label, sheet_list in fault_sheet_map.items():
    raw_sheets = pd.read_excel(faulty_data_path, sheet_name=sheet_list)
    df = pd.concat([raw_sheets[k] for k in raw_sheets.keys()], axis=0, ignore_index=True)
    df.drop(columns=['TIMESTAMP', 'NISTIrradiance', 'NISTTemp'], inplace=True, errors='ignore')
    df.reset_index(drop=True, inplace=True)
    df['Status'] = status_label
    fault_frames.append(df)

FaultyData = pd.concat(fault_frames, axis=0, ignore_index=True)
FaultyData.dropna(axis=0, inplace=True)
FaultyData.reset_index(drop=True, inplace=True)

# ==========================================
# 3. STRATIFIED SHUFFLE SPLITTING
# ==========================================
print("\n[*] Stratifying HealthyData by irradiance (Ir1) and FaultyData by fault type...")

# Build 10-percentile irradiance bins for HealthyData (matching original notebook)
number_of_bins = 10
bins = [-np.inf]
for i in range(number_of_bins):
    percentile = (100 / number_of_bins) * (i + 1)
    if percentile != 100:
        element = np.percentile(HealthyData['Ir1'], percentile)
        if element == 0:
            continue
        bins.append(element)
bins.append(np.inf)

ir_labels = list(range(len(bins) - 1))
categories = pd.cut(HealthyData['Ir1'], bins=bins, labels=ir_labels)

# Split HealthyData (Train/Valid/Test)
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
for train_idx, test_idx in splitter.split(HealthyData, categories):
    train_healthy_temp = HealthyData.iloc[train_idx].reset_index(drop=True)
    test_healthy = HealthyData.iloc[test_idx].reset_index(drop=True)
    categories_train = categories.iloc[train_idx].reset_index(drop=True)

splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
for train_idx, valid_idx in splitter_val.split(train_healthy_temp, categories_train):
    train_healthy = train_healthy_temp.iloc[train_idx].reset_index(drop=True)
    valid_healthy = train_healthy_temp.iloc[valid_idx].reset_index(drop=True)

# Split FaultyData (Train/Valid/Test)
splitter_f = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
for train_idx, test_idx in splitter_f.split(FaultyData, FaultyData['Status']):
    train_faulty_temp = FaultyData.iloc[train_idx].reset_index(drop=True)
    test_faulty = FaultyData.iloc[test_idx].reset_index(drop=True)

splitter_f_val = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
for train_idx, valid_idx in splitter_f_val.split(train_faulty_temp, train_faulty_temp['Status']):
    train_faulty = train_faulty_temp.iloc[train_idx].reset_index(drop=True)
    valid_faulty = train_faulty_temp.iloc[valid_idx].reset_index(drop=True)

# Concatenate and shuffle splits (matching original notebook)
train_set = shuffle(pd.concat([train_healthy, train_faulty], ignore_index=True), random_state=SEED).reset_index(drop=True)
valid_set = shuffle(pd.concat([valid_healthy, valid_faulty], ignore_index=True), random_state=SEED).reset_index(drop=True)
test_set  = shuffle(pd.concat([test_healthy, test_faulty], ignore_index=True), random_state=SEED).reset_index(drop=True)

# ==========================================
# 4. TENSORFLOW ENCODING & NUMPY EXPORT
# ==========================================
print("\n[*] Generating and exporting target Numpy Arrays...")

x_train_ = train_set.drop(columns=["Status"]).to_numpy(dtype=np.float32)
y_train_ = train_set["Status"].to_numpy()

x_valid_ = valid_set.drop(columns=["Status"]).to_numpy(dtype=np.float32)
y_valid_ = valid_set["Status"].to_numpy()

x_test_ = test_set.drop(columns=["Status"]).to_numpy(dtype=np.float32)
y_test_ = test_set["Status"].to_numpy()

# Exact original class ordering (0: No fault, 1: Short-circuit, 2: Partial-Shading, 3: Grid, 4: Open-circuit)
vocab = ['No fault', 'Short-circuit fault', 'Partial-Shading fault', 'Grid fault', 'Open-circuit fault']
indices = tf.range(len(vocab), dtype=tf.int64)

table_init = tf.lookup.KeyValueTensorInitializer(vocab, indices)
table = tf.lookup.StaticHashTable(table_init, default_value=len(vocab))

y_train_idx = table.lookup(tf.constant(y_train_)).numpy()
y_valid_idx = table.lookup(tf.constant(y_valid_)).numpy()
y_test_idx = table.lookup(tf.constant(y_test_)).numpy()

np.save(os.path.join(SIMULINK_DATA_DIR, "x_train.npy"), x_train_)
np.save(os.path.join(SIMULINK_DATA_DIR, "x_valid.npy"), x_valid_)
np.save(os.path.join(SIMULINK_DATA_DIR, "x_test.npy"), x_test_)

np.save(os.path.join(SIMULINK_DATA_DIR, "y_train.npy"), y_train_idx)
np.save(os.path.join(SIMULINK_DATA_DIR, "y_valid.npy"), y_valid_idx)
np.save(os.path.join(SIMULINK_DATA_DIR, "y_test.npy"), y_test_idx)

print("[*] Simulink Preprocessing Pipeline Completed Successfully!")
