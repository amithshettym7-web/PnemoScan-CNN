# 🫁 PneumoScan – Pneumonia Screening Using CNN

### Deep Learning | Computer Vision | Flask | Python

PneumoScan is an educational deep learning project that uses Convolutional Neural Networks (CNN) and MobileNetV2 transfer learning to classify chest X-ray images into two dataset categories:

- NORMAL
- PNEUMONIA

The project combines a trained deep learning model with a Flask-based web application, allowing users to upload chest X-ray images and view the model's predicted class and score.

---

## 🌐 Live Demo

**Live Website:** ADD_YOUR_DEPLOYED_RENDER_URL_HERE

**GitHub Repository:** PnemoScan-CNN

> The live demo link will become available after deploying the application.

---

## 📌 1. Project Overview

Pneumonia is a respiratory condition that can be associated with changes visible in chest X-ray images.

This project demonstrates how deep learning and computer vision can be applied to image classification.

The system uses MobileNetV2, a pretrained convolutional neural network, and fine-tunes it using a chest X-ray dataset.

The trained model is integrated into a Flask web application.

### Main Features

- Chest X-ray image upload.
- Image preprocessing and resizing.
- CNN-based image classification.
- MobileNetV2 transfer learning.
- NORMAL and PNEUMONIA output classes.
- Prediction score display.
- Model performance visualization.
- Confusion matrix and classification metrics.
- Responsive web interface.

---

## 🎯 2. Problem Statement

Manual examination of medical images requires trained healthcare professionals.

This academic project explores how deep learning can be used to classify chest X-ray images into predefined categories.

The objective is to develop an image-classification demonstration using CNN architecture and integrate the trained model into a user-friendly website.

---

## 📂 3. Dataset

**Dataset:** Chest X-Ray Images (Pneumonia)

**Source:** Kaggle

**Dataset author:** Paul Timothy Mooney

The dataset contains chest X-ray images divided into:

- Training dataset
- Validation dataset
- Testing dataset

Each dataset contains two categories:

```text
chest_xray/
│
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

The dataset is not included in this GitHub repository because of its size.

Download it separately from Kaggle and place the extracted `chest_xray` folder inside `dataset/`.

---

## 🧠 4. Model Architecture

This project uses MobileNetV2 with transfer learning.

### Architecture

1. Input Layer – 224 × 224 × 3
2. Rescaling Layer
3. MobileNetV2 pretrained feature extractor
4. Global Average Pooling
5. Batch Normalization
6. Dense Layer – 128 neurons, ReLU
7. Dropout – 0.4
8. Output Layer – 1 neuron, Sigmoid

### Training Process

**Phase 1: Transfer Learning**

- Load pretrained MobileNetV2 weights.
- Freeze the pretrained base model.
- Train the classification layers.

**Phase 2: Fine-Tuning**

- Unfreeze selected MobileNetV2 layers.
- Keep Batch Normalization layers frozen.
- Continue training with a lower learning rate.

### Loss Function

Binary Cross Entropy

### Optimizer

Adam

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

---

## 🛠️ 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning |
| Keras | CNN model development |
| MobileNetV2 | Transfer learning |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation |
| Flask | Backend development |
| HTML | Website structure |
| CSS | Website styling |
| JavaScript | Frontend functionality |
| Git | Version control |
| GitHub | Source code hosting |

---

## 📁 6. Project Structure

```text
PnemoScan-CNN/
│
├── dataset/
│   └── chest_xray/
│
├── model/
│   └── pneumonia_model.keras
│
├── results/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   └── metrics.json
│
├── training/
│   ├── train.py
│   └── evaluate.py
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── uploads/
│
├── templates/
│   ├── index.html
│   ├── prediction.html
│   ├── about.html
│   └── performance.html
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

Generated files such as the trained model and performance graphs may appear after training.

The dataset, virtual environment, and uploaded temporary images are excluded from Git tracking.

---

## ⚙️ 7. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible version supported by your TensorFlow installation.
- VS Code.
- Git.
- Kaggle dataset.

### Step 1: Clone the repository

```bash
git clone https://github.com/amithshettym7-web/PnemoScan-CNN.git
```

### Step 2: Navigate to the project

```bash
cd PnemoScan-CNN
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows:

```powershell
venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Add the dataset

Download and extract the Kaggle chest X-ray dataset.

Place it inside:

```text
dataset/chest_xray/
```

Ensure that the train, test, and val folders contain NORMAL and PNEUMONIA subfolders.

---

## 🚀 8. Train the CNN Model

Run the following command from the project root:

```bash
python training/train.py --data-dir dataset/chest_xray
```

The training program performs:

1. Dataset loading.
2. Image preprocessing.
3. Data augmentation.
4. Class-weight calculation.
5. Transfer learning.
6. Model fine-tuning.
7. Test dataset evaluation.
8. Performance visualization.
9. Model saving.

The trained model is saved as:

```text
model/pneumonia_model.keras
```

Performance results are saved inside:

```text
results/
```

**Note:** Training is required before running the application if the trained model is not already available.

---

## 🌐 9. Run the Web Application

After training is complete, run:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

### How to Use

1. Open the PneumoScan website.
2. Upload a chest X-ray image.
3. Submit the image.
4. The application preprocesses the image.
5. The trained model generates a prediction.
6. The website displays the predicted dataset class and model score.

---

## 📊 10. Model Performance

The project evaluates the model using:

| Metric | Description |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Correct positive predictions among positive predictions |
| Recall | Positive samples correctly identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |

The generated performance files are available in the `results/` directory.

Use the actual values from `metrics.json` when reporting model performance.

---

## 🔮 11. Future Enhancements

- Improve model generalization.
- Experiment with other CNN architectures.
- Add Grad-CAM visualization.
- Improve frontend user experience.
- Add additional model evaluation tools.
- Deploy the application publicly.
- Improve image preprocessing and validation.

---

## 👨‍💻 12. Developer

**Amith Shetty**

AIML Engineering Student

Project: PneumoScan – Pneumonia Screening Using CNN

GitHub: amithshettym7-web

---

## ⚠️ 13. Disclaimer

This project is developed strictly for educational and academic demonstration purposes.

It is not a clinically validated medical device and must not be used for diagnosis, treatment decisions, or other healthcare decisions.

The model's output is a machine-learning classification score, not a medically reliable probability.

Always consult qualified healthcare professionals for medical concerns.

---

## ⭐ Acknowledgements

- Kaggle Chest X-Ray Images (Pneumonia) dataset.
- TensorFlow and Keras.
- MobileNetV2 architecture.
- Open-source Python community.

the live link https://amithshettym7-web.github.io/PnemoScan-CNN/
