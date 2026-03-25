# Fruit & Leaf Detection – CNN Model

A Convolutional Neural Network (CNN) project to detect **Mango, Cashew, Guava, Almond, and Orange** by their fruits and leaves using Transfer Learning (MobileNetV2).

## 📁 Project Structure

```
CNN_Model/
├── config.py                    # Central configuration (paths, hyperparameters)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── project_roadmap.md           # Detailed project plan
│
├── dataset/
│   ├── raw/                     # Raw images (one folder per class)
│   │   ├── Mango_Fruit/
│   │   ├── Mango_Leaf/
│   │   ├── Cashew_Fruit/
│   │   ├── Cashew_Leaf/
│   │   ├── Guava_Fruit/
│   │   ├── Guava_Leaf/
│   │   ├── Almond_Fruit/
│   │   ├── Almond_Leaf/
│   │   ├── Orange_Fruit/
│   │   └── Orange_Leaf/
│   ├── train/                   # Auto-generated training split
│   ├── val/                     # Auto-generated validation split
│   └── test/                    # Auto-generated test split
│
├── scripts/
│   ├── setup_class_folders.py   # Creates raw/ class folders
│   ├── split_dataset.py         # Splits raw → train/val/test
│   ├── preprocess.py            # Data loading & augmentation pipeline
│   ├── model.py                 # MobileNetV2 model architecture
│   ├── train.py                 # Full training pipeline
│   ├── evaluate.py              # Evaluation, confusion matrix, reports
│   └── convert_tflite.py        # Convert to TFLite for mobile
│
├── models/
│   ├── best_model.keras         # Best model (auto-saved during training)
│   └── final_model.keras        # Final model after all epochs
│
├── logs/
│   ├── classification_report.txt
│   └── confusion_matrix.png
│
├── webapp/
│   ├── app.py                   # Flask web application
│   ├── templates/
│   │   └── index.html           # Frontend UI
│   └── static/
│       ├── css/style.css        # Styling
│       ├── js/main.js           # Client-side logic
│       └── uploads/             # Uploaded images (runtime)
│
└── mobile/
    └── fruit_leaf_model.tflite  # TFLite model for mobile apps
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up data folders
```bash
python scripts/setup_class_folders.py
```
→ Then add your images to each folder inside `dataset/raw/`.

### 3. Split dataset
```bash
python scripts/split_dataset.py
```

### 4. Train the model
```bash
python scripts/train.py
```

### 5. Evaluate
```bash
python scripts/evaluate.py
```

### 6. Launch the web app
```bash
python webapp/app.py
```
Open `http://127.0.0.1:5000` in your browser.

### 7. Convert to TFLite (for mobile)
```bash
python scripts/convert_tflite.py
```
