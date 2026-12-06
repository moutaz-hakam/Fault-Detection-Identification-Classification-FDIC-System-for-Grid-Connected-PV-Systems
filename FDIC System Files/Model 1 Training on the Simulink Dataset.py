"""
Three-Stage Fault Diagnosis Framework: Deep Learning Pipeline (Simulink Dataset)
Associated with: "A Three-Stage Fault Diagnosis Framework for Grid-Connected
Photovoltaic Systems: Machine versus Deep Learning Approaches"
"""

import numpy as np
import tensorflow as tf
import os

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
    print(f"[!] Error loading data. Ensure .npy files are in {DATA_DIR}")
    raise e

x_shape = (x_train.shape[1],)

# Define Filters (0 represents 'No fault' in the Simulink encoding)
train_normal_filter = y_train == 0
valid_normal_filter = y_valid == 0
test_normal_filter  = y_test == 0

train_faulty_filter = y_train != 0
valid_faulty_filter = y_valid != 0
test_faulty_filter  = y_test != 0

# ==========================================
# STAGE 1: FAULT DETECTOR (AUTOENCODER)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 1: Training Fault Detector")
print("="*50)

# Stage 1 Hyperparameters (Matches Fault Detector (1).ipynb & Fig. 4a)
EPOCHS_S1 = 1000
BATCH_SIZE_S1 = 32
LR_S1 = 0.0005
LOSS_S1 = 'mse'
ES_PATIENCE_S1 = 100
RLR_PATIENCE_S1 = 80
RLR_FACTOR_S1 = 0.9

x_train_stage1 = x_train[train_normal_filter]
x_valid_stage1 = x_valid[valid_normal_filter]
x_test_stage1  = x_test[test_normal_filter]

s1_mean = np.mean(x_train_stage1, axis=0)
s1_var = np.var(x_train_stage1, axis=0)

s1_encoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=x_shape, name='Input_layer'),
    tf.keras.layers.Normalization(mean=s1_mean, variance=s1_var, name='Normalization_layer'),
    tf.keras.layers.Dense(27, activation='LeakyReLU', kernel_initializer='he_normal', name='Hidden_1'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(20, activation='LeakyReLU', kernel_initializer='he_normal', name='Hidden_2'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(10, activation='LeakyReLU', kernel_initializer='he_normal', name='Coding_layer')
], name="S1_Encoder")

s1_decoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(10,)),
    tf.keras.layers.Dense(20, activation='LeakyReLU', kernel_initializer='he_normal', name='Hidden_3'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(27, activation='LeakyReLU', kernel_initializer='he_normal', name='Hidden_4'),
    tf.keras.layers.Dense(x_shape[0], activation=None, kernel_initializer='he_normal', name='Output_layer')
], name="S1_Decoder")

fault_detector_autoencoder = tf.keras.models.Sequential([s1_encoder, s1_decoder], name="Fault_Detector")
fault_detector_autoencoder.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=LR_S1), loss=LOSS_S1)

s1_model_path = os.path.join(MODELS_OUT_DIR, "fault_detector_autoencoder.h5")
s1_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='loss', patience=ES_PATIENCE_S1, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=RLR_FACTOR_S1, patience=RLR_PATIENCE_S1, min_lr=1e-7),
    tf.keras.callbacks.ModelCheckpoint(filepath=s1_model_path, monitor='loss', save_best_only=True)
]

print(f"[*] Training Fault Detector on {len(x_train_stage1)} normal instances...")
fault_detector_autoencoder.fit(
    x_train_stage1, x_train_stage1,
    epochs=EPOCHS_S1, batch_size=BATCH_SIZE_S1,
    validation_data=(x_valid_stage1, x_valid_stage1),
    callbacks=s1_callbacks, verbose=1
)

s1_test_loss = fault_detector_autoencoder.evaluate(x_test_stage1, x_test_stage1, verbose=0)
print(f"[*] Stage 1 Test MSE: {s1_test_loss:.6f}")


# ==========================================
# STAGE 2: KNOWN-FAULT DETECTOR (AUTOENCODER)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 2: Training Known-Fault Detector")
print("="*50)

# Stage 2 Hyperparameters (Matches Known-Fault Detector.ipynb & Fig. 4b)
EPOCHS_S2 = 50000
BATCH_SIZE_S2 = 16
LR_S2 = 0.001
LOSS_S2 = 'mse'
ES_PATIENCE_S2 = 100
RLR_PATIENCE_S2 = 800
RLR_FACTOR_S2 = 0.5

x_train_stage2 = x_train[train_faulty_filter]
x_valid_stage2 = x_valid[valid_faulty_filter]
x_test_stage2  = x_test[test_faulty_filter]

s2_mean = np.mean(x_train_stage2, axis=0)
s2_var = np.var(x_train_stage2, axis=0)

s2_encoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=x_shape, name='Input_layer'),
    tf.keras.layers.Normalization(mean=s2_mean, variance=s2_var, name='Normalization_layer'),
    tf.keras.layers.Dense(25, activation='elu', kernel_initializer='he_normal', name='Hidden_1'),
    tf.keras.layers.Dense(10, activation='elu', kernel_initializer='he_normal', name='Coding_layer')
], name="S2_Encoder")

s2_decoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(10,)),
    tf.keras.layers.Dense(25, activation='elu', kernel_initializer='he_normal', name='Hidden_2'),
    tf.keras.layers.Dense(x_shape[0], activation=None, kernel_initializer='he_normal', name='Output_layer')
], name="S2_Decoder")

known_fault_detector_autoencoder = tf.keras.models.Sequential([s2_encoder, s2_decoder], name="Known_Fault_Detector")
known_fault_detector_autoencoder.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=LR_S2), loss=LOSS_S2)

s2_model_path = os.path.join(MODELS_OUT_DIR, "known_fault_detector_autoencoder.h5")
s2_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='loss', patience=ES_PATIENCE_S2, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=RLR_FACTOR_S2, patience=RLR_PATIENCE_S2, min_lr=1e-5),
    tf.keras.callbacks.ModelCheckpoint(filepath=s2_model_path, monitor='loss', save_best_only=True)
]

print(f"[*] Training Known-Fault Detector on {len(x_train_stage2)} instances...")
known_fault_detector_autoencoder.fit(
    x_train_stage2, x_train_stage2,
    epochs=EPOCHS_S2, batch_size=BATCH_SIZE_S2,
    validation_data=(x_valid_stage2, x_valid_stage2),
    callbacks=s2_callbacks, verbose=1
)

s2_test_loss = known_fault_detector_autoencoder.evaluate(x_test_stage2, x_test_stage2, verbose=0)
print(f"[*] Stage 2 Test MSE: {s2_test_loss:.6f}")


# ==========================================
# STAGE 3: KNOWN-FAULT CLASSIFIER (FNN)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 3: Training Known-Fault Classifier")
print("="*50)

# Stage 3 Hyperparameters (Matches Known-Fault Classifier (1).ipynb & Fig. 5b)
EPOCHS_S3 = 5000
BATCH_SIZE_S3 = 16
LR_S3 = 0.001
LOSS_S3 = tf.keras.losses.SparseCategoricalCrossentropy()
ES_PATIENCE_S3 = 800
RLR_PATIENCE_S3 = 800
RLR_FACTOR_S3 = 0.5

# Adjusting outputs to range [0, 3] for the 4 Simulink fault classes
y_train_stage3 = y_train[train_faulty_filter].reshape(-1, 1) - 1
y_valid_stage3 = y_valid[valid_faulty_filter].reshape(-1, 1) - 1
y_test_stage3  = y_test[test_faulty_filter].reshape(-1, 1) - 1

number_of_neurons_per_layer = 50
number_of_hidden_layers = 3

known_fault_detector_classifier = tf.keras.models.Sequential(name="Known_Fault_Classifier")
known_fault_detector_classifier.add(tf.keras.layers.Input(shape=x_shape))
known_fault_detector_classifier.add(tf.keras.layers.Normalization(mean=s2_mean, variance=s2_var))

for _ in range(number_of_hidden_layers):
    known_fault_detector_classifier.add(tf.keras.layers.Dense(number_of_neurons_per_layer, kernel_initializer="he_normal"))
    known_fault_detector_classifier.add(tf.keras.layers.BatchNormalization())
    known_fault_detector_classifier.add(tf.keras.layers.Activation('elu'))

known_fault_detector_classifier.add(tf.keras.layers.Dense(4, activation='softmax'))

known_fault_detector_classifier.compile(
    optimizer=tf.keras.optimizers.Nadam(learning_rate=LR_S3),
    loss=LOSS_S3,
    metrics=['accuracy']
)

s3_model_path = os.path.join(MODELS_OUT_DIR, "known_fault_classifier.h5")
s3_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='loss', patience=ES_PATIENCE_S3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=RLR_FACTOR_S3, patience=RLR_PATIENCE_S3, min_lr=5e-5),
    tf.keras.callbacks.ModelCheckpoint(filepath=s3_model_path, monitor='val_accuracy', save_best_only=True)
]

print(f"[*] Training Known-Fault Classifier on {len(x_train_stage2)} instances...")
known_fault_detector_classifier.fit(
    x_train_stage2, y_train_stage3,
    epochs=EPOCHS_S3, batch_size=BATCH_SIZE_S3,
    validation_data=(x_valid_stage2, y_valid_stage3),
    callbacks=s3_callbacks, verbose=1
)

s3_eval_results = known_fault_detector_classifier.evaluate(x_test_stage2, y_test_stage3, verbose=0)
for metric_name, value in zip(known_fault_detector_classifier.metrics_names, s3_eval_results):
    print(f"[*] Stage 3 {metric_name}: {value:.4f}")

print("\n[*] Pipeline Complete: All models and checkpoints configured and saved securely.")
