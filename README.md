📘 Overview

This project builds a Convolutional Neural Network (CNN) model to classify flower images into multiple categories.
Using TensorFlow and Keras, the model learns to identify different flower species directly from images without manual feature extraction.
It demonstrates the power of deep learning for image classification with a simple yet effective architecture.

🚀 Features

Loads dataset automatically from TensorFlow Datasets (tfds) — no manual upload required.

Implements CNN architecture for image classification.

Performs training and validation with live accuracy tracking.

Visualizes training and validation accuracy/loss using Matplotlib.

Outputs final test accuracy after evaluation.

Can be easily extended to include image prediction and model saving.

🧠 Dataset

Dataset Name: TensorFlow Flowers Dataset (tf_flowers)

Number of Classes: 5 (Daisy, Dandelion, Roses, Sunflowers, Tulips)

Source: TensorFlow Datasets - Flowers

TensorFlow automatically downloads and prepares the dataset in your system.

🏗️ Model Architecture

The model uses a standard CNN pipeline:

Input Layer: 180x180 RGB images

Convolutional Layers: Extract spatial features

MaxPooling Layers: Reduce spatial dimensions

Flatten Layer: Converts 2D maps to 1D vector

Dense Layers: Learn class-specific features

Output Layer: Softmax activation for multi-class classification

Optimizer: Adam
Loss Function: Sparse Categorical Crossentropy
Metrics: Accuracy

⚙️ Requirements

Make sure you have the following libraries installed:

pip install tensorflow matplotlib

🧩 How to Run

Clone this repository or copy the code file.

Run the Python script:

python flower_classification.py


The dataset will download automatically.

You’ll see:

Training progress in the console

Accuracy graph after training

Final test accuracy printed at the end

📊 Output

Graph: Displays training vs validation accuracy and loss.

Console Output: Shows final test accuracy (e.g., Test Accuracy: 83.27%).

Optional (can be added):

Image Predictions: Display sample test images with predicted flower names.

Saved Model: Store trained model as flower_model.h5 for reuse.

🔒 Security & Ethics Note

Dataset used is public and for research/educational purposes.

Model should not be used for commercial or medical purposes without retraining and validation.

💡 Future Enhancements

Add data augmentation to improve accuracy.

Implement transfer learning (e.g., using MobileNet or VGG16).

Build a web app interface for real-time flower classification.

Enable model export to TensorFlow Lite for mobile deployment.
