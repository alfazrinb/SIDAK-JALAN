
# Import Package
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "core_dummy_project_v2")
IMG_DIR = os.path.join(DATA_DIR, "images")
CSV_IDX = os.path.join(DATA_DIR, "core_image_index_dummy.csv")

df = pd.read_csv(CSV_IDX)
df["label"] = df["meets_spec"].astype(str)
df["image_path"] = df["image_file"].apply(lambda f: os.path.join(IMG_DIR, f))

train_df, val_df = train_test_split(
    df[["image_path", "label"]],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True,
)
val_datagen = ImageDataGenerator(rescale=1./255)

def make_gen(dataframe, datagen, shuffle=True):
    return datagen.flow_from_dataframe(
        dataframe,
        x_col="image_path",
        y_col="label",
        target_size=IMG_SIZE,
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )

train_gen = make_gen(train_df, train_datagen, shuffle=True)
val_gen = make_gen(val_df, val_datagen, shuffle=False)

base_model = EfficientNetB0(
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    weights="imagenet"
)
base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.3)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5
)

# Optionally, you can unfreeze some layers and fine-tune further.

models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)
model_path = os.path.join(models_dir, "core_visual_risk_model.h5")
model.save(model_path)
print(f"Model saved to {model_path}")