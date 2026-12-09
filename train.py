
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15

# Load training images
train_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

# Load validation images
val_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

# Get disease class names
class_names = train_data.class_names

print("Disease Classes:", class_names)

# Save class names
with open(BASE_DIR / "classes.json", "w") as file:
    json.dump(class_names, file)

# Improve dataset loading performance
train_data = train_data.prefetch(tf.data.AUTOTUNE)
val_data = val_data.prefetch(tf.data.AUTOTUNE)

# Create CNN model
model = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    # Image normalization
    layers.Rescaling(1.0 / 255),

    # Data augmentation
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),

    # Convolution layer 1
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Convolution layer 2
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Convolution layer 3
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Fully connected layers
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    # Output layer
    layers.Dense(len(class_names), activation="softmax")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()

# Stop training if validation loss stops improving
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[early_stop]
)

# Evaluate the model
loss, accuracy = model.evaluate(val_data)

print(f"Validation Accuracy: {accuracy * 100:.2f}%")

# Save the trained model
model.save(BASE_DIR / "plant_model.keras")

print("Model saved successfully!")

# Plot training and validation accuracy
plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Plant Disease Prediction Model")
plt.legend()
plt.grid(True)

plt.savefig(BASE_DIR / "accuracy_graph.png")
plt.show()
