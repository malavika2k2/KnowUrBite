import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# =====================
# CONFIG
# =====================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = "data/processed/images"
EPOCHS = 10

# =====================
# DATA
# =====================
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =====================
# LOAD STAGE 1 MODEL
# =====================
model = keras.models.load_model("models/stage1_v2.keras")

# =====================
# FINE-TUNING
# =====================
base_model = model.layers[1]   # EfficientNetV2 backbone
base_model.trainable = True

# Freeze most layers, unfreeze only last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# IMPORTANT: recompile with LOW LR
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================
# TRAIN
# =====================
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

model.save("models/final_model_v2.keras")
print("✅ Stage 2 (Fine-tuning) completed and saved.")
