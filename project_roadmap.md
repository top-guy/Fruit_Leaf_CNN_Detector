# Fruit and Leaf Detection CNN Project Roadmap

This document outlines the step-by-step process for building a Convolutional Neural Network (CNN) to detect Mango, Cashew, Guava, Almond, and Orange based on their fruits and leaves. This is a comprehensive guide from start to finish.

## Phase 1: Data Collection & Curation

1. **Dataset Sourcing**
   - Search public datasets like Kaggle (e.g., "Fruit dataset", "PlantVillage", "Leaf disease dataset").
   - If specific classes (like Cashew or Almond leaves) are hard to find, you may need to scrape images from Google Images or Bing using a script, or take photos manually.
2. **Class Organization**
   - You need 10 distinct classes if distinguishing between fruits and leaves:
     - `Mango_Fruit`, `Mango_Leaf`
     - `Cashew_Fruit`, `Cashew_Leaf`
     - `Guava_Fruit`, `Guava_Leaf`
     - `Almond_Fruit`, `Almond_Leaf`
     - `Orange_Fruit`, `Orange_Leaf`
     *(Alternatively, you could have 5 classes if the model just predicts the plant type regardless of whether the image is a fruit or leaf, but distinguishing them is usually better).*
3. **Data Cleaning**
   - Manually review images to remove irrelevant ones, blurry photos, or watermarked images.
   - Ensure an approximately equal number of images per class (target: ~500 to 1,000 images per class) to avoid class imbalance.

## Phase 2: Data Preprocessing & Augmentation

1. **Train/Validation/Test Split**
   - Split your dataset into:
     - **Training Set** (70-80%): Used to train the model.
     - **Validation Set** (10-15%): Used to tune hyperparameters during training.
     - **Testing Set** (10-15%): Used only once at the end to evaluate final performance.
2. **Image Resizing**
   - Standardize all images to a fixed size required by CNNs (e.g., $224 \times 224$ pixels).
3. **Data Augmentation**
   - Apply transformations to the training set to prevent Overfitting and make the model robust.
   - Common augmentations include: rotation, zooming, horizontal/vertical flipping, and brightness adjustments.
4. **Normalization**
   - Scale pixel values from [0, 255] to [0, 1] or [-1, 1].

## Phase 3: Model Selection & Architecture

1. **Choosing the Framework**
   - **TensorFlow/Keras** or **PyTorch** are the industry standards. (TensorFlow is often easier for beginners).
2. **Selecting a Network Architecture**
   - **Custom CNN**: Build a simple CNN from scratch (Conv2D -> MaxPooling2D -> Flatten -> Dense). Good for learning.
   - **Transfer Learning (Recommended)**: Use a pre-trained model (like MobileNetV2, ResNet50, or EfficientNet). These models have already learned to extract features from millions of images.
     - *MobileNetV2* is highly recommended for faster training and potential deployment on mobile/web.
3. **Model Customization**
   - If using Transfer Learning, replace the final classification layer with a new Dense layer containing 10 neurons (for 10 classes) and a `softmax` activation function.

## Phase 4: Model Training

1. **Compilation**
   - **Loss Function:** `categorical_crossentropy` (since you have multiple classes).
   - **Optimizer:** `Adam` (standard and very effective, starting with a learning rate of ~0.001 or 0.0001).
   - **Metrics:** `accuracy`.
2. **Callbacks setup**
   - **EarlyStopping:** Stops training if the validation accuracy stops improving, saving time and preventing overfitting.
   - **ModelCheckpoint:** Saves the model weights whenever it achieves a new best performance on the validation set.
3. **Execution**
   - Train the model (fit it to the training data) for multiple epochs (e.g., 20-50 epochs) while monitoring validation accuracy.

## Phase 5: Evaluation & Testing

1. **Performance Metrics**
   - Evaluate the model on the unseen **Testing Set**.
   - Look beyond accuracy. Generate a **Classification Report** to check:
     - *Precision:* How many of the predicted "Mango leaves" were actually Mango leaves?
     - *Recall:* How many actual "Mango leaves" did the model successfully find?
     - *F1-Score:* Harmonic mean of precision and recall.
2. **Confusion Matrix**
   - Plot a confusion matrix to see where the model gets confused (e.g., does it often mistake an Almond leaf for a Guava leaf?).
3. **Fine-Tuning**
   - If performance is low, try unfreezing some layers of the pre-trained model and training with a very low learning rate, or gather more data for underperforming classes.

## Phase 6: Interface & Deployment (Bonus for FYP)

1. **Web Interface (Python)- Mandatory too**
   - Use **Flask** or **FastAPI** paired with a simple HTML/CSS frontend.
2. **Mobile Deployment (Mandatory too)**
   - Convert the model to TensorFlow Lite (`.tflite`) if you plan to build an Android/iOS app.

## Phase 7: Final Year Project Documentation

Your thesis or report should vaguely follow this structure:
1. **Introduction:** Problem statement, objectives, and scope.
2. **Literature Review:** Previous research on crop/leaf disease detection using Deep Learning.
3. **Methodology:** Describe your dataset, preprocessing steps, and CNN architecture (include diagrams).
4. **Results & Discussion:** Present training graphs (loss/accuracy curves), confusion matrix, and discuss challenges faced.
5. **Conclusion:** Summary of findings and future recommendations.

---
**Next Steps:**
If you want to get hands-on right away, the first step is to create a script to organize your dataset or build a simple web scraper to download images. Let me know what you want to tackle first!
