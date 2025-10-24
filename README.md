# X-Ray Image Classification 

A deep-learning project that uses **TensorFlow/Keras** to classify **chest X-ray images** into three categories:
- **COVID-19**
- **Pneumonia**
- **Normal**

This project demonstrates how to build, train, and evaluate a Convolutional Neural Network (CNN) for medical image classification using a custom dataset structure.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset Structure](#dataset-structure)
3. [Model Architecture](#model-architecture)
4. [Training Process](#training-process)
5. [Evaluation](#evaluation)
6. [Requirements](#requirements)
7. [How to Run](#how-to-run)
8. [Results](#results)
9. [Future Improvements](#future-improvements)
10. [License](#license)

---

## 🩺 Project Overview

This project trains a Convolutional Neural Network (CNN) to detect chest conditions from X-ray images.  
It includes:
- Automatic **data augmentation** and **train/validation split**
- **Early stopping** to prevent overfitting
- **Model checkpointing** to save the best weights
- Visualization of training and validation accuracy
- Evaluation on a test set

---

## Dataset Setup/Structure

This project uses a public chest X-ray dataset available on Kaggle.

### Option 1: COVID-19 Radiography Dataset
Download from Kaggle:  
[https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

After downloading:
1. Extract the archive (e.g., `covid19-radiography-database.zip`)
2. Organize the folders like this:
Your dataset should follow this folder layout:

```
dataset/
├── train/
│   ├── Covid/
│   ├── Normal/
│   └── Pneumonia/
└── test/
    ├── Covid/
    ├── Normal/
    └── Pneumonia/
```

Each subfolder contains respective image samples (e.g., `.jpg`, `.png`).

---

## Model Architecture

The CNN defined in `script.py` includes:
- **3 convolutional blocks** (Conv2D + MaxPooling2D)
- **Flatten** layer to convert features
- **Dense (128 units)** with ReLU activation
- **Dropout (0.5)** to reduce overfitting
- **Softmax output layer (3 units)** for classification

```python
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')
])
```

Loss: **Categorical Crossentropy**  
Optimizer: **Adam**  
Metric: **Accuracy**

---

## Training Process

The model uses data augmentation and automatic validation splitting:

```python
train_gen = ImageDataGenerator(
    rescale=1/255,
    rotation_range=10,
    zoom_range=0.1,
    validation_split=0.2
)
```

Callbacks used:
- **EarlyStopping** – stops when validation accuracy stops improving
- **ModelCheckpoint** – saves the best model automatically

Training example:

```python
model.fit(
    train_data,
    validation_data=validation_data,
    epochs=20,
    callbacks=[EarlyStopping(...), ModelCheckpoint(...)]
)
```

---

## Evaluation

After training, the model is evaluated on the test dataset:

```python
test_loss, test_acc = model.evaluate(test_data)
print("Test Accuracy:", test_acc)
```

Saved models:
- `best_model.keras` — best validation accuracy
- `covid_classifier_model.keras` — final model

---

## Requirements

Install dependencies:

```bash
pip install tensorflow matplotlib
```

Make sure you are using **Python 3.8+** and **TensorFlow 2.x or later**.

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/patdal1810/Xray-Classifier.git
   cd Xray-classifier
   ```

2. Place your dataset in the `dataset/` directory.

3. Run the training script:
   ```bash
   python script.py
   ```

4. After training:
   - Accuracy and validation curves will appear.
   - Model files will be saved in the project directory.

---

## Results

Example console output:

```
Found 1200 images belonging to 3 classes.
Found 300 images belonging to 3 classes.
Epoch 1/20
...
Epoch 7/20
Test Accuracy: 0.89
```

Generated files:
- `best_model.keras`
- `covid_classifier_model.keras`
- Optional plots (training accuracy/loss)

---

## Future Improvements

- Add **confusion matrix** and **classification report**
- Track **loss curves** and **AUC**
- Apply **transfer learning** using pretrained models (MobileNetV2, VGG16)
- Build a **Flask web interface** for image upload and prediction

---

## License

This project is licensed under the **MIT License**.  
You may use, modify, and distribute it freely for educational and research purposes.
