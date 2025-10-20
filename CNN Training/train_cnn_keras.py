import keras 
from keras import layers, models, utils, callbacks, preprocessing
import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter


IMAGE_SIZE = (28, 28)  
BATCH_SIZE = 32
EPOCHS = 50
DATASET_PATH = "cnn_dataset"


CSVLogger = callbacks.CSVLogger
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
csv_logger = CSVLogger(os.path.join(log_dir, "training_log.csv"), append=False)

train_ds_raw = utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE
)

val_ds_raw = utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE
)

# === CLASS LABELS ===
class_names = train_ds_raw.class_names
num_classes = len(class_names)

# === DATA AUGMENTATION & NORMALIZATION ===
data_augmentation = keras.Sequential([
    layers.RandomRotation(0.1),                    # Xoay lớn hơn
    layers.RandomZoom(0.1),                        # Zoom nhiều hơn
    layers.RandomTranslation(0.15, 0.15),            # Dịch xa hơn
    layers.RandomContrast(0.1),                    # Tăng độ tương phản
    layers.RandomBrightness(0.1),                  # Thay đổi độ sáng (Keras >= 2.10)
    layers.GaussianNoise(0.1),                     # Thêm nhiễu Gaussian
])
normalization_layer = layers.Rescaling(1.0 / 255)

train_ds = train_ds_raw.map(lambda x, y: (normalization_layer(data_augmentation(x)), y))
val_ds = val_ds_raw.map(lambda x, y: (normalization_layer(x), y))

# === CLASS WEIGHT ===

all_labels = []
for _, labels in train_ds.unbatch():
    all_labels.append(labels.numpy())

all_labels = np.array(all_labels)

class_weight_values = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(all_labels),
    y=all_labels
)
class_weight_dict = {i: w for i, w in enumerate(class_weight_values)}
print("Class Weights:", class_weight_dict)

# === GHI THỐNG KÊ SỐ LƯỢNG MẪU THEO CLASS ===
label_counts = Counter(all_labels)
with open("class_counts.txt", "w") as f:
    for label_idx in range(num_classes):
        label_name = class_names[label_idx]
        count = label_counts[label_idx]
        f.write(f"{label_idx} ({label_name}): {count} samples\n")

# === CNN MODEL (NÂNG CẤP) ===
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation='softmax')
])



# === COMPILE MODEL ===
model.compile(
    optimizer='adam',
    loss=keras.losses.SparseCategoricalCrossentropy(),
    
    metrics=['accuracy']
)
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6)

# === TRAIN MODEL ===
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    #class_weight=class_weight_dict,
    callbacks= [early_stop, reduce_lr,csv_logger]
)

model.save("character_recognition_model.keras")
model.save("character_recognition_model.h5")
model.export("character_recognition_model.onnx", format="onnx")