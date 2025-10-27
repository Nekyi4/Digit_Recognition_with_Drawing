# Digit Recognition with Drawing

## Setup
Install required packages:
```
pip install tensorflow pillow numpy
```

## Project Description
This project, developed for an AI course, explores the robustness and generalization of digit recognition models. It uses MNIST as an example to analyze how well trained models perform on both standard test data and user-generated handwritten input.

## Usage

1. **Train the Model**
run model.py script
- Trains a CNN on MNIST and saves the model as `mnist_cnn.h5`.

2. **Interactive Drawing and Prediction**
run drawing.py script
- Opens a simple Tkinter canvas where you can draw digits.
- Buttons:
  - `Clear`: Erase the canvas.
  - `Save & Predict`: Save the drawing and show the predicted digit.
