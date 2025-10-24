from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np


# load trained model
model = load_model('covid_classifier_model.keras')

# Define class lebel
class_label = {0: 'Covid-19', 1: 'Normal', 2: 'Pneumonia'}

# preprocess image
img = image.load_img('vp.jpg', target_size=(150, 150))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Make Prediction
prediction = model.predict(img_array)
predicted_index = np.argmax(prediction)
predicted_label = class_label[predicted_index]


# Return message to the user
if predicted_label == 'Covid-19':
    print("This is a Covid Patient")
elif predicted_label == 'Normal':
    print("This is a Normal Patient")
else:
    print("This is a Pneumonia Patient")

print("\nClass Proberbilities:")
for i, label in class_label.items():
    print(f"{label} : {prediction[0][i]*100:.2f}%")
