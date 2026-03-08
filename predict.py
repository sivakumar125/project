import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

IMG_SIZE = 224
class_names = ['Eosinophil', 'Lymphocyte', 'Monocyte', 'Neutrophil']

model = tf.keras.models.load_model("models/hematovision_model.h5")

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    return class_names[class_index], confidence
