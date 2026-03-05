import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 224
BATCH_SIZE = 32

datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    "data",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print("Loading trained model...")

model = tf.keras.models.load_model("models/mobilenet_model.h5")

print("Predicting...")

pred = model.predict(data)

y_pred = np.argmax(pred, axis=1)

print("\nClassification Report:\n")
print(classification_report(data.classes, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(data.classes, y_pred))