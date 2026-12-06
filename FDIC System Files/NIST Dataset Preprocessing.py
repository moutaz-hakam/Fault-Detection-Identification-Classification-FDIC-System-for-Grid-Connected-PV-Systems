"""
NIST Photovoltaic Dataset Preprocessing & Synthetic Fault Injection
Associated with: "A Three-Stage Fault Diagnosis Framework for Grid-Connected
Photovoltaic Systems: Machine versus Deep Learning Approaches"

This script performs data extraction, cleaning, multi-sensor synthetic fault
injection (for Stage 2 unknown fault identification), and stratified splitting
for the NIST ground-mount operational dataset.
"""

import numpy as np
import pandas as pd
import os
import random
import time
from sklearn.model_selection import StratifiedShuffleSplit
import tensorflow as tf

# ==========================================
# 0. CONFIGURATION & SETUP
# ==========================================
# Ensure reproducible randomized fault generation
random.seed(42)
np.random.seed(42)

pd.set_option('display.max_columns', 99)

# Define directories
BASE_DIR = os.getcwd()
NIST_DIR = os.path.join(BASE_DIR, "Data", "NIST", "onesec-Ground-2017", "2017")
DATA_OUT_DIR = os.path.join(BASE_DIR, "Data", "NIST")
MODELS_OUT_DIR = os.path.join(BASE_DIR, "Models", "NIST")

# Ensure output directories exist
os.makedirs(DATA_OUT_DIR, exist_ok=True)
os.makedirs(MODELS_OUT_DIR, exist_ok=True)

# 32 selected variables matching Table 2 in the manuscript
columns_to_read = [
    "TIMESTAMP", 'Pyra1_Wm2', 'Pyra2_Wm2', 'AmbTemp_C',
    'InvVDVoltage_V', 'ShuntCurrent_A_1', 'ShuntCurrent_A_2',
    'ShuntCurrent_A_3', 'ShuntCurrent_A_4', 'ShuntCurrent_A_5',
    'ShuntCurrent_A_6', 'ShuntCurrent_A_7',
    'InvVDCin', 'InvIDCin', 'InvFreq', 'InvPAC_kW',
    'InvVPVin', 'InvPDC_kW', 'PwrMtrIa', 'PwrMtrIb',
    'PwrMtrIc', 'PwrMtrFreq', 'PwrMtrVa', 'PwrMtrVb', 'PwrMtrVc', 'PwrMtrP_kW',
    'PwrMtrP_kVAR', 'PwrMtrP_kVA', 'PwrMtrPF', 'PwrMtrVaTHDMax',
    'PwrMtrVbTHDMax', 'PwrMtrVcTHDMax', 'RTD_C_1', "InvOpStatus", "InvMainFault"
]


# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
def InverterStatus(input_):
    """Maps numerical operational status codes to categorical labels."""
    if input_ == 0:
        return "Sleep state"
    elif input_ == 1:
        return "Startup delay state"
    elif input_ == 2:
        return "AC precharge state"
    elif input_ == 3:
        return "DC precharge state"
    elif input_ == 4:
        return "Idle state"
    elif input_ == 5:
        return "Power track state"
    # Note: Preserved original strict logic for exact reproducibility
    elif (input_ == 6) and (input_ == 7) and (input_ == 8):
        return "Reserved"
    elif input_ == 9:
        return "Fault state"
    elif input_ == 10:
        return "Initialization state"
    elif input_ == 11:
        return "Disabled state"
    elif input_ == 12:
        return "Latching fault state"
    elif input_ == -999:
        return "Unknown (-999)"
    else:
        return "Unknown"


def InverterMainFault(input_):
    """Maps numerical fault codes to categorical fault labels (Stage 3 targets)."""
    if input_ == 0:
        return "No fault"
    elif input_ == 1:
        return "Drive fault"
    elif input_ == 2:
        return "Voltage fault"
    elif input_ == 4:
        return "Grid fault"
    elif input_ == 8:
        return "Temperature fault"
    elif input_ == 16:
        return "System fault"
    elif input_ == -7999.0:
        return "Latching fault"
    elif input_ == -999:
        return "Unknown (-999)"
    else:
        return "Unknown"


def fetch_data(directory_):
    """Iterates through monthly folders to aggregate 1-second resolution CSVs."""
    print(f"[*] Fetching operational data from: {directory_}")
    start_time = time.time()

    data_list = []
    for dir_ in os.listdir(directory_):
        month_path = os.path.join(directory_, dir_)
        if os.path.isdir(month_path):
            month_data = [
                pd.read_csv(os.path.join(month_path, file), usecols=columns_to_read)
                for file in os.listdir(month_path) if file.endswith('.csv')
            ]
            if month_data:
                data_list.append(pd.concat(month_data, ignore_index=True))

    full_data = pd.concat(data_list, ignore_index=True)
    print(f"[*] Data fetching complete in {time.time() - start_time:.2f} seconds. Total rows: {len(full_data)}")
    return full_data


# ==========================================
# 2. DATA EXTRACTION & CLEANING
# ==========================================
# Fetch, filter nighttime data, and remove unknown operational statuses
data = fetch_data(NIST_DIR)

print("[*] Filtering nighttime measurements and parsing labels...")
data = data.loc[(data["Pyra1_Wm2"] > 0) & (data["InvOpStatus"] != -999)].copy()

# Apply mapping functions
data["InvOpStatus"] = data["InvOpStatus"].apply(InverterStatus)
data["InvMainFault"] = data["InvMainFault"].apply(InverterMainFault)

# Save intermediate raw dataset (preserving original indexing behavior)
raw_data_path = os.path.join(DATA_OUT_DIR, "row_data.csv")
print(f"[*] Saving raw filtered data to {raw_data_path}...")
data.to_csv(raw_data_path, compression="gzip")

# Reading the just created CSV file
data = pd.read_csv(raw_data_path, compression="gzip")

# ==========================================
# 3. SYNTHETIC UNKNOWN FAULT INJECTION (STAGE 2)
# ==========================================
print("\n[*] ==========================================")
print("[*] Initiating Synthetic Multi-Sensor Fault Injection")
print("[*] ==========================================")

data_faulty = data.copy()

# Define features suitable for simulated failure
sensor_cols = [c for c in data.columns
               if c.lower() not in ['timestamp', 'datetime', 'label', 'class',
                                    'power track state', 'invopstatus', 'invmainfault', 'unnamed: 0']]

# Precompute stats for nonsense generation
arr = data[sensor_cols].to_numpy(dtype=float)
sensor_stats = pd.DataFrame({'mean': arr.mean(axis=0), 'std': arr.std(axis=0, ddof=1)}, index=sensor_cols)

n_faults = 15000
fault_indices = np.random.choice(data.index, size=n_faults, replace=False)
data_faulty['fault_type'] = 'normal'

print(f"[*] Injecting faults into {n_faults} random samples...")
start_time = time.time()

count = 0
for idx in fault_indices:
    # Randomly select 1 to 3 sensors to corrupt
    n_sensors_failed = random.choices([1, 2, 3], weights=[0.4, 0.4, 0.2])[0]
    sensors = random.sample(sensor_cols, n_sensors_failed)

    fault_labels = []

    for sensor in sensors:
        fault_kind = random.choice(['zero', 'nonsense'])

        if fault_kind == 'zero':
            data_faulty.at[idx, sensor] = 0.0
            fault_labels.append(f'{sensor}_zero')

        elif fault_kind == 'nonsense':
            mean_val = sensor_stats.at[sensor, 'mean']
            std_val = sensor_stats.at[sensor, 'std']
            new_val = mean_val + random.choice([-1, 1]) * std_val * random.uniform(10, 30)
            data_faulty.at[idx, sensor] = np.float64(new_val)
            fault_labels.append(f'{sensor}_nonsense')

    # Assign combined fault signature label
    data_faulty.at[idx, 'fault_type'] = '+'.join(fault_labels)

    count += 1
    if count % 2500 == 0:
        print(f"    -> Processed {count}/{n_faults} faulty instances...")

print(f"[*] Injection complete in {time.time() - start_time:.2f} seconds.")

# Isolate faulty dataset and save
data_faulty['label'] = np.where(data_faulty['fault_type'] == 'normal', 'normal', 'faulty')
faulty_only = data_faulty[data_faulty['label'] == 'faulty'].copy()

synthetic_faults_path = os.path.join(DATA_OUT_DIR, "NIST_synthetic_sensor_faults.csv")
faulty_only.to_csv(synthetic_faults_path, index=False)

# Export pure feature NumPy array for Models Testing NIST.ipynb
unknown_faults_df = faulty_only.drop(
    columns=["InvMainFault", "TIMESTAMP", "fault_type", "InvOpStatus", "Unnamed: 0", "label"],
    errors="ignore"
)
unknown_faults_np = unknown_faults_df.to_numpy(dtype=np.float64)
np.save(os.path.join(DATA_OUT_DIR, "unknown_faults.npy"), unknown_faults_np)

print("\n[*] Synthetic Fault Injection Summary:")
print(faulty_only['fault_type'].value_counts().head(5))
print(f"[*] Total unknown faulty samples exported: {len(faulty_only)} (shape: {unknown_faults_np.shape})\n")

# ==========================================
# 4. STRATIFIED SHUFFLE SPLITTING
# ==========================================
print("[*] Generating Irradiance bins for Stratified Splitting...")

n = 7
bin_ = [-np.inf]
for i in range(n):
    q = data["Pyra1_Wm2"].quantile((1 / n) * (i + 1))
    bin_.append(q)
bin_.append(np.inf)

labels = [str(x) for x in list(range(n + 1))]
irradiance_cat = pd.cut(data["Pyra1_Wm2"], bins=bin_, labels=labels)

# Concatenate fault label and irradiance bin for deep stratification
categories = data["InvMainFault"].str.cat([irradiance_cat], sep=", ")
data = data.drop(columns=["InvOpStatus", "Unnamed: 0"], errors="ignore")


def temperature(input_):
    """Groups temperature/voltage faults into isolated categories."""
    if "Temperature fault" in input_:
        return "Temperature fault"
    elif "Voltage fault" in input_:
        return "Voltage fault"
    else:
        return input_


categories = categories.apply(temperature)

# Add Categories column without overwriting InvMainFault
data["Categories"] = categories.values

# Drop Temperature faults from training data (matches manuscript Section 2.1.2.2)
data = data[data["InvMainFault"] != "Temperature fault"].reset_index(drop=True)

print("[*] Performing primary split (Test: 20%)...")
split = StratifiedShuffleSplit(test_size=0.2, n_splits=1, random_state=13)

train_set, test_set = None, None
for train_index, test_index in split.split(data, data["Categories"]):
    train_set = data.iloc[train_index].reset_index(drop=True)
    test_set = data.iloc[test_index].reset_index(drop=True)

print("[*] Performing secondary split (Validation: 20% of Train)...")
split_val = StratifiedShuffleSplit(test_size=0.2, n_splits=1, random_state=13)

train_set_new, valid_set = None, None
for train_index, valid_index in split_val.split(train_set, train_set["Categories"]):
    train_set_new = train_set.iloc[train_index].reset_index(drop=True)
    valid_set = train_set.iloc[valid_index].reset_index(drop=True)

# Save split datasets
print("[*] Exporting Train/Valid/Test DataFrames...")
train_set_new.to_csv(os.path.join(DATA_OUT_DIR, "train_set.csv"), compression="gzip", index=False)
valid_set.to_csv(os.path.join(DATA_OUT_DIR, "valid_set.csv"), compression="gzip", index=False)
test_set.to_csv(os.path.join(DATA_OUT_DIR, "test_set.csv"), compression="gzip", index=False)

# ==========================================
# 5. TENSORFLOW ENCODING & NUMPY EXPORT
# ==========================================
print("[*] Generating and exporting Numpy Arrays for Model Training...")

# Columns to drop to isolate the feature vector X
drop_cols = ["Categories", "InvMainFault", "TIMESTAMP", "index", "Unnamed: 0", "level_0"]

x_train_ = train_set_new.drop(columns=drop_cols, errors="ignore").to_numpy()
y_train_ = train_set_new["InvMainFault"].to_numpy()

x_valid_ = valid_set.drop(columns=drop_cols, errors="ignore").to_numpy()
y_valid_ = valid_set["InvMainFault"].to_numpy()

x_test_ = test_set.drop(columns=drop_cols, errors="ignore").to_numpy()
y_test_ = test_set["InvMainFault"].to_numpy()

# TensorFlow Vocabulary Table for One-Hot Encoding (3 classes: No fault, Latching fault, Voltage fault)
vocab = ["No fault", "Latching fault", "Voltage fault"]
indices = tf.range(len(vocab), dtype=tf.int64)

table_init = tf.lookup.KeyValueTensorInitializer(vocab, indices)
table = tf.lookup.StaticVocabularyTable(table_init, 1)

y_train_1_hot = tf.one_hot(table.lookup(tf.constant(y_train_)), len(vocab))
y_valid_1_hot = tf.one_hot(table.lookup(tf.constant(y_valid_)), len(vocab))
y_test_1_hot = tf.one_hot(table.lookup(tf.constant(y_test_)), len(vocab))

# Export Numpy arrays
np.save(os.path.join(DATA_OUT_DIR, "x_train.npy"), x_train_)
np.save(os.path.join(DATA_OUT_DIR, "x_valid.npy"), x_valid_)
np.save(os.path.join(DATA_OUT_DIR, "x_test.npy"), x_test_)

np.save(os.path.join(DATA_OUT_DIR, "y_train.npy"), np.array(y_train_1_hot))
np.save(os.path.join(DATA_OUT_DIR, "y_valid.npy"), np.array(y_valid_1_hot))
np.save(os.path.join(DATA_OUT_DIR, "y_test.npy"), np.array(y_test_1_hot))

print("[*] Preprocessing Pipeline Completed Successfully!")
