import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
import math

# Initialize the Flask application
app = Flask(__name__)

# Sigmoid function definition, used to scale the output of the LinearSVM model
def sigmoid(x):
    """
    This function applies the sigmoid activation function to a given input.

    Args:
        x: The input value (or array) to apply the sigmoid function to.
        
    Returns:
        The sigmoid-transformed value (or array).
    """
    return 1 / (1 + np.exp(-x))  # Using np.exp for better performance with NumPy

# Load the scaler object that was used for training to scale incoming data
try:
    # The path to the scaler binary file
    with open(r"C:\Users\pavan\Downloads\Predict-the-Earlier-Stages-of-Alzheimer-s-disease\Predict-the-Earlier-Stages-of-Alzheimer-s-disease\scaler.bin", "rb") as fp:
        # Deserialize the scaler from the file
        scaler = pickle.load(fp)
except Exception as e:
    print(f"Error loading scaler: {e}")
    scaler = None

# Load the Linear Support Vector Machine (SVM) model
try:
    # Path to the LinearSVM model file
    with open(r"C:\Users\pavan\Downloads\Predict-the-Earlier-Stages-of-Alzheimer-s-disease\Predict-the-Earlier-Stages-of-Alzheimer-s-disease\LinearSVM.bin", "rb") as fp:
        # Deserialize the LinearSVM model from the file
        model1 = pickle.load(fp)
except Exception as e:
    print(f"Error loading LinearSVM model: {e}")
    model1 = None

# Load the Logistic Regression model
try:
    # Path to the LogisticRegression model file
    with open(r"C:\Users\pavan\Downloads\Predict-the-Earlier-Stages-of-Alzheimer-s-disease\Predict-the-Earlier-Stages-of-Alzheimer-s-disease\LogisticRegression.bin", "rb") as fp:
        # Deserialize the Logistic Regression model from the file
        model2 = pickle.load(fp)
except Exception as e:
    print(f"Error loading LogisticRegression model: {e}")
    model2 = None

# Home route that renders the initial page
@app.route('/')
def home():
    """
    The home route which renders the index.html page.

    Returns:
        The HTML page for the home route.
    """
    return render_template('index.html')

# Route for prediction after receiving POST request with input data
@app.route('/predict', methods=['POST'])
def predict():
    """
    This route handles prediction requests.
    It receives data via POST, processes it, and returns the prediction result.
    
    Returns:
        The rendered index.html page with the prediction result.
    """
    try:
        # Collect input features from the form on the HTML page
        # 'request.form.values()' is a list of input values from the form
        int_features = [[float(x) for x in request.form.values()]]
        
        # Scale the input features using the scaler object that was loaded
        final_features = scaler.transform(int_features)
        
        # Predict using the LinearSVM model (output is a decision function score)
        out1 = sigmoid(model1.decision_function(final_features))  # LinearSVM output
        # Predict using the Logistic Regression model (output is the probability)
        out2 = model2.predict_proba(final_features)[:, 1]  # LogisticRegression output

        # Average the probabilities of both models to get a final output
        # np.mean() calculates the average of the two model outputs
        final_output = np.mean((out1, out2), axis=0)

        # Round the final output to two decimal places for display
        output = str(round(final_output[0] * 100, 2))

        # Determine the Alzheimer's disease risk based on the predicted output
        if final_output[0] >= 0.5:
            result = f'Chance of Alzheimer\'s disease: {output}% - High Risk'
        else:
            result = f'Chance of Alzheimer\'s disease: {output}% - Low Risk'

        # Return the prediction result to be displayed on the HTML page
        return render_template('index.html', prediction_text=result)

    except Exception as e:
        # If there is an error during prediction, display an error message
        return render_template('index.html', prediction_text=f"Error during prediction: {e}")

# Main function to run the Flask app
if __name__ == "__main__":
    """
    This block will run the Flask web application.
    Set 'debug=False' for production environment to disable debugging features.
    """
    app.run(debug=True)  # Running the Flask app with debugging enabled. Change to 'debug=False' for production.
