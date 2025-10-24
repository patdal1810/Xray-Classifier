import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt 
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =============== Data Loading ========================

train_gen = ImageDataGenerator(rescale=1/255, rotation_range=10, zoom_range=0.1, validation_split=0.2)
val_gen = ImageDataGenerator(rescale=1/255)

# Training Set
train_data = train_gen.flow_from_directory(
    'dataset/train',
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# Validation Set
validation_data = train_gen.flow_from_directory(
    'dataset/train',
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# Test Set
test_data = val_gen.flow_from_directory(
    'dataset/test',
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
)




# =============== The Model =======================

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    # 3 x 3 x 4 = 36
    # [x1, x2, ........... x36]

    Dense(128, activation='relu'),

    Dropout(0.5),

    Dense(3, activation='softmax')

    # [[0.9, 0.03, 0.04]] This is a covid patient

])


# =============== Compiling of Model =================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# ================== Training the Model ===========================
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True),
    ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True)
]
history = model.fit(
    train_data,
    validation_data= validation_data,
    epochs=20
)

# ================== Visulization ===============

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.show()



# ==================== Test ==================
test_loss, test_acc = model.evaluate(test_data)
print("Test Accuraccy:", test_acc)

model.save('covid_classifier_model.keras')
