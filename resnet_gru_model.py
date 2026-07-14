import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense, Dropout, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import keras_tuner as kt

# Load dataset
data = pd.read_csv("AirData.csv")

# Separate features and target
X = data.drop(columns=["Severity", "Accident_ID"])
y = data["Severity"]

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reshape for GRU [samples, timesteps, features]
X_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X_reshaped, y_categorical, test_size=0.2, random_state=42
)

# Model Builder for Hyperparameter Tuning
def build_model(hp):
    input_layer = Input(shape=(X_train.shape[1], X_train.shape[2]))

    # GRU layer
    gru_units = hp.Int("gru_units", 32, 128, step=32)
    x = GRU(gru_units, activation="tanh", return_sequences=False)(input_layer)
    x = Dropout(hp.Float("dropout_gru", 0.2, 0.5, step=0.1))(x)

    # Residual blocks
    for i in range(hp.Int("res_blocks", 1, 3)):
        res_units = hp.Int(f"dense_units_{i}", 32, 128, step=32)
        res = Dense(res_units, activation="relu")(x)
        res = Dropout(hp.Float(f"dropout_dense_{i}", 0.2, 0.5, step=0.1))(res)
        res = Dense(res_units, activation="relu")(res)

        # Shape alignment before Add()
        if x.shape[-1] != res.shape[-1]:
            x = Dense(res_units)(x)

        x = Add()([x, res])

    # Output layer
    output = Dense(y_categorical.shape[1], activation="softmax")(x)

    model = Model(inputs=input_layer, outputs=output)
    model.compile(
        optimizer=Adam(
            learning_rate=hp.Choice("learning_rate", [1e-2, 1e-3, 5e-4, 1e-4])
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# Hyperparameter Tuning
tuner = kt.RandomSearch(
    build_model,
    objective="val_accuracy",
    max_trials=10,
    executions_per_trial=1,
    directory="tuner_results",
    project_name="gru_resnet_fixed",
)

print(" Searching for best hyperparameters...")
tuner.search(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32, verbose=1)

# Get best hyperparameters
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print("\n Best Hyperparameters:")
for k, v in best_hps.values.items():
    print(f"{k}: {v}")

# Build best model
model = tuner.hypermodel.build(best_hps)

# Train Best Model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    verbose=1
)

# Evaluation
y_pred = model.predict(X_val)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_val, axis=1)

acc = accuracy_score(y_true, y_pred_classes)
prec = precision_score(y_true, y_pred_classes, average='weighted')
rec = recall_score(y_true, y_pred_classes, average='weighted')
f1 = f1_score(y_true, y_pred_classes, average='weighted')
cm = confusion_matrix(y_true, y_pred_classes)

print("\n=== Evaluation Metrics ===")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1-Score: {f1:.4f}")

print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_true, y_pred_classes, target_names=le.classes_))

# Plot Training
plt.figure(figsize=(6,4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy (Tuned GRU + ResNet)")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training vs Validation Loss (Tuned GRU + ResNet)")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()
