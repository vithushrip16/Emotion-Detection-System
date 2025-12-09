import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models, optimizers

# ------------------- CONFIG -------------------

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20   # you can change later
NUM_CLASSES = 7  # angry, disgust, fear, happy, sad, surprise, neutral

# Path to your faces data (relative to this file)
DATA_DIR = os.path.join("..", "data", "faces")
MODELS_DIR = os.path.join("..", "models")

# ------------------- DATA PIPELINE -------------------

if not os.path.isdir(DATA_DIR):
    raise FileNotFoundError(
        f"DATA_DIR not found: {DATA_DIR}\n"
        "Make sure your dataset is in ../data/faces/<emotion>/image.jpg"
    )

# Data augmentation + normalization
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# Create models folder if not exists
os.makedirs(MODELS_DIR, exist_ok=True)

# Save class index mapping (label -> index)
class_indices_path = os.path.join(MODELS_DIR, "face_class_indices.json")
with open(class_indices_path, "w") as f:
    json.dump(train_gen.class_indices, f, indent=4)
print(f"Saved face class indices to {class_indices_path}")

print("Class indices:", train_gen.class_indices)

# ------------------- MODEL DEFINITION -------------------

# VGG16 base model
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

# Freeze base model for initial training
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    loss="categorical_crossentropy",
    optimizer=optimizers.Adam(learning_rate=1e-4),
    metrics=["accuracy"]
)

model.summary()

# ------------------- TRAINING -------------------

checkpoint_path = os.path.join(MODELS_DIR, "face_best.keras")
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

earlystop_cb = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=[checkpoint_cb, earlystop_cb]
)

# ------------------- SAVE FINAL MODEL -------------------

final_model_path = os.path.join(MODELS_DIR, "face_model.keras")
model.save(final_model_path)
print(f"Final face emotion model saved to {final_model_path}")
print(f"Best model during training saved to {checkpoint_path}")

