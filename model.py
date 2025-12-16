from tensorflow.keras.models import load_model
model = load_model("models/core_visual_risk_model.h5")
model.summary()