
# Plant Disease Prediction

An AI-based plant disease prediction system that uses
Convolutional Neural Networks (CNN) and deep learning
to identify diseases from plant leaf images.

## Features

- Interactive and user-friendly web interface
- Plant leaf image upload and preview
- CNN-based disease prediction
- Image preprocessing using OpenCV
- Disease confidence score
- Class probability visualization
- Disease descriptions and common symptoms
- Recommended preventive actions
- Responsive green-themed interface

## Model Performance

- Validation Accuracy: 93.49%
- Model Architecture: Convolutional Neural Network
- Input Image Size: 128 x 128 pixels
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy

## Disease Classification

The current model classifies potato leaf images into:

- Healthy
- Early Blight
- Late Blight

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Streamlit
- Matplotlib
- HTML and CSS

## Dataset

PlantVillage Dataset:

https://www.kaggle.com/datasets/emmarex/plantdisease

Download and arrange the images as follows:

    dataset/
        Early_Blight/
        Healthy/
        Late_Blight/

## Installation

Clone the repository:

    git clone https://github.com/akarapuvyshnavi9/plant-disease-prediction.git

Navigate to the project directory:

    cd plant-disease-prediction

Create a virtual environment:

    python -m venv venv

Activate the virtual environment on Windows CMD:

    venv\Scripts\activate

Install the required dependencies:

    pip install -r requirements.txt

## Model Training

    python train.py

The training process generates:

- plant_model.keras
- classes.json
- accuracy_graph.png

## Run the Application

    python -m streamlit run app.py

Open the application at:

http://localhost:8501

## Model Accuracy Graph

![Model Accuracy](accuracy_graph.png)

## Future Enhancements

- Support for additional plant species
- Real-time camera-based disease detection
- Mobile application integration
- Expanded disease classification
- Cloud deployment

## Limitations

The current model is trained on potato leaf images.
The reported accuracy is validation accuracy.
Predictions are intended for educational purposes
and are not a confirmed agricultural diagnosis.

## Author

Akarapu Vyshnavi

GitHub: https://github.com/akarapuvyshnavi9
