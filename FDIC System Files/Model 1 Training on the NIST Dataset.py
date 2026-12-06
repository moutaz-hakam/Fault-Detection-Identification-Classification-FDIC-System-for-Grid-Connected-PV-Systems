"""
Three-Stage Fault Diagnosis Framework: Deep Learning Pipeline (NIST Dataset)
Associated with: "A Three-Stage Fault Diagnosis Framework for Grid-Connected
Photovoltaic Systems: Machine versus Deep Learning Approaches"

This script trains all three stages of the Deep Learning framework sequentially:
- Stage 1: Fault Detector (Autoencoder)
- Stage 2: Known-Fault Detector (Autoencoder)
- Stage 3: Known-Fault Classifier (DNN)
"""

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
import os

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

x_shape = (x_train.shape[1],)

# Define Filters (Index 0 is 'No fault', Indexes 1 & 2 are known faults)
train_normal_filter = y_train[:, 0] == 1
valid_normal_filter = y_valid[:, 0] == 1
test_normal_filter  = y_test[:, 0] == 1

train_faulty_filter = y_train[:, 0] != 1
valid_faulty_filter = y_valid[:, 0] != 1
test_faulty_filter  = y_test[:, 0] != 1

# ==========================================
# STAGE 1: FAULT DETECTOR (AUTOENCODER)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 1: Training Fault Detector")
print("="*50)

# Stage 1 Hyperparameters (Matches Fault Detector (3).ipynb & Table 9)
EPOCHS_S1 = 1000
BATCH_SIZE_S1 = 64
LR_S1 = 0.001
PATIENCE_S1 = 200

x_train_stage1 = x_train[train_normal_filter]
x_valid_stage1 = x_valid[valid_normal_filter]
x_test_stage1  = x_test[test_normal_filter]

s1_mean = np.mean(x_train_stage1, axis=0)
s1_var = np.var(x_train_stage1, axis=0)

s1_encoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=x_shape, name='S1_Input'),
    tf.keras.layers.Normalization(mean=s1_mean, variance=s1_var, name='S1_Norm'),
    tf.keras.layers.Dense(27, activation='LeakyReLU', kernel_initializer='he_normal'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(20, activation='LeakyReLU', kernel_initializer='he_normal'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(10, activation='LeakyReLU', kernel_initializer='he_normal', name='S1_Latent')
], name="S1_Encoder")

s1_decoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(10,)),
    tf.keras.layers.Dense(20, activation='LeakyReLU', kernel_initializer='he_normal'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(27, activation='LeakyReLU', kernel_initializer='he_normal'),
    tf.keras.layers.Dense(x_shape[0], activation=None, kernel_initializer='he_normal', name='S1_Output')
], name="S1_Decoder")

fault_detector_autoencoder = tf.keras.models.Sequential([s1_encoder, s1_decoder], name="Fault_Detector")
fault_detector_autoencoder.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=LR_S1), loss='mse')

s1_model_path = os.path.join(MODELS_OUT_DIR, "fault_detector_autoencoder.h5")
s1_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE_S1, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(filepath=s1_model_path, monitor='val_loss', save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=130, min_lr=1e-7)
]

print(f"[*] Training Fault Detector on {len(x_train_stage1)} normal instances...")
fault_detector_autoencoder.fit(
    x_train_stage1, x_train_stage1,
    epochs=EPOCHS_S1, batch_size=BATCH_SIZE_S1,
    validation_data=(x_valid_stage1, x_valid_stage1),
    callbacks=s1_callbacks, verbose=1
)

print("\n[*] Evaluating Fault Detector on Testing Set (Normal Instances):")
s1_test_loss = fault_detector_autoencoder.evaluate(x_test_stage1, x_test_stage1, verbose=0)
print(f"    -> Test MSE: {s1_test_loss:.6f}")


# ==========================================
# STAGE 2: KNOWN-FAULT DETECTOR (AUTOENCODER)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 2: Training Known-Fault Detector")
print("="*50)

# Stage 2 Hyperparameters (Matches Table 9)
EPOCHS_S2 = 100
BATCH_SIZE_S2 = 32
LR_S2 = 0.001
PATIENCE_S2 = 70

x_train_stage2 = x_train[train_faulty_filter]
x_valid_stage2 = x_valid[valid_faulty_filter]
x_test_stage2  = x_test[test_faulty_filter]

s2_mean = np.mean(x_train_stage2, axis=0)
s2_var = np.var(x_train_stage2, axis=0)

s2_classes = y_train[train_faulty_filter]
s2_class_weights_arr = compute_class_weight("balanced", classes=np.unique(np.argmax(s2_classes, axis=1)), y=np.argmax(s2_classes, axis=1))
s2_class_weights = dict(enumerate(s2_class_weights_arr, start=1))

train_instance_weights = np.where(s2_classes[:, 2] == 1, s2_class_weights[2], s2_class_weights[1])
valid_instance_weights = np.where(y_valid[valid_faulty_filter][:, 2] == 1, s2_class_weights[2], s2_class_weights[1])

s2_encoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=x_shape, name='S2_Input'),
    tf.keras.layers.Normalization(mean=s2_mean, variance=s2_var, name='S2_Norm'),
    tf.keras.layers.Dense(25, activation='elu', kernel_initializer='he_normal'),
    tf.keras.layers.Dense(10, activation='elu', kernel_initializer='he_normal', name='S2_Latent')
], name="S2_Encoder")

s2_decoder = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(10,)),
    tf.keras.layers.Dense(25, activation='elu', kernel_initializer='he_normal'),
    tf.keras.layers.Dense(x_shape[0], activation=None, kernel_initializer='he_normal', name='S2_Output')
], name="S2_Decoder")

known_fault_detector_autoencoder = tf.keras.models.Sequential([s2_encoder, s2_decoder], name="Known_Fault_Detector")
known_fault_detector_autoencoder.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=LR_S2), loss='mse')

s2_model_path = os.path.join(MODELS_OUT_DIR, "known_fault_detector_autoencoder.h5")
s2_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE_S2, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(filepath=s2_model_path, monitor='val_loss', save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=20, min_lr=1e-5)
]

print(f"[*] Training Known-Fault Detector on {len(x_train_stage2)} instances...")
known_fault_detector_autoencoder.fit(
    x_train_stage2, x_train_stage2,
    sample_weight=train_instance_weights,
    epochs=EPOCHS_S2, batch_size=BATCH_SIZE_S2,
    validation_data=(x_valid_stage2, x_valid_stage2, valid_instance_weights),
    callbacks=s2_callbacks, verbose=1
)

print("\n[*] Evaluating Known-Fault Detector on Testing Set:")
s2_test_loss = known_fault_detector_autoencoder.evaluate(x_test_stage2, x_test_stage2, verbose=0)
print(f"    -> Test MSE: {s2_test_loss:.6f}")


# ==========================================
# STAGE 3: KNOWN-FAULT CLASSIFIER (DNN)
# ==========================================
print("\n" + "="*50)
print("[*] STAGE 3: Training Known-Fault Classifier")
print("="*50)

# Stage 3 Hyperparameters (Matches Known-Fault Classifier (3).ipynb & Table 9)
EPOCHS_S3 = 200
BATCH_SIZE_S3 = 32
LR_S3 = 0.0005
PATIENCE_S3 = 20

y_train_stage3 = np.argmax(y_train[train_faulty_filter][:, [1, 2]], axis=1).astype(np.float32).reshape(-1, 1)
y_valid_stage3 = np.argmax(y_valid[valid_faulty_filter][:, [1, 2]], axis=1).astype(np.float32).reshape(-1, 1)
y_test_stage3  = np.argmax(y_test[test_faulty_filter][:, [1, 2]], axis=1).astype(np.float32).reshape(-1, 1)

s3_class_weights_arr = compute_class_weight("balanced", classes=np.unique(y_train_stage3.ravel()), y=y_train_stage3.ravel())
s3_class_weights = dict(enumerate(s3_class_weights_arr, start=0))

known_fault_classifier = tf.keras.models.Sequential(name="Known_Fault_Classifier")
known_fault_classifier.add(tf.keras.layers.Input(shape=x_shape, name='S3_Input'))
known_fault_classifier.add(tf.keras.layers.Normalization(mean=s2_mean, variance=s2_var, name='S3_Norm'))

for _ in range(5):
    known_fault_classifier.add(tf.keras.layers.Dense(100, kernel_initializer="he_normal"))
    known_fault_classifier.add(tf.keras.layers.BatchNormalization())
    known_fault_classifier.add(tf.keras.layers.Activation('elu'))

known_fault_classifier.add(tf.keras.layers.Dense(1, activation='sigmoid', name='S3_Output'))

optimizer_s3 = tf.keras.optimizers.Nadam(learning_rate=LR_S3)
known_fault_classifier.compile(
    optimizer=optimizer_s3,
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
    ]
)

s3_model_path = os.path.join(MODELS_OUT_DIR, "known_fault_classifier.h5")
s3_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE_S3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(filepath=s3_model_path, monitor='val_loss', save_best_only=True)
]

print(f"[*] Training Known-Fault Classifier on {len(x_train_stage2)} instances...")
known_fault_classifier.fit(
    x_train_stage2, y_train_stage3,
    class_weight=s3_class_weights,
    epochs=EPOCHS_S3, batch_size=BATCH_SIZE_S3,
    validation_data=(x_valid_stage2, y_valid_stage3),
    callbacks=s3_callbacks, verbose=1
)

print("\n[*] Evaluating Known-Fault Classifier on Testing Set:")
s3_eval_results = known_fault_classifier.evaluate(x_test_stage2, y_test_stage3, verbose=0)
for metric_name, value in zip(known_fault_classifier.metrics_names, s3_eval_results):
    print(f"    -> {metric_name}: {value:.4f}")

print("\n[*] Completed")
