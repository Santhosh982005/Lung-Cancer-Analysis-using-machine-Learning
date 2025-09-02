import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from pyngrok import ngrok
from flask import Flask, request, jsonify, render_template
import tempfile
import logging
import warnings

# Suppress TensorFlow warnings and logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress all logs except errors
warnings.filterwarnings("ignore", category=UserWarning)

# Disable GPU usage if not needed (use only CPU)
tf.config.set_visible_devices([], 'GPU')

# Initialize Flask app and configure the template folder
app = Flask(__name__, template_folder='/content/drive/MyDrive/Colab Notebooks/LungCancerPrediction/flask_app/templates')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Model path
model_path = '/content/drive/MyDrive/Colab Notebooks/LungCancerPrediction/model/lung_cancer_prediction_cnn_model.h5'

# Load model
model = None
try:
    model = tf.keras.models.load_model(model_path)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading model: {e}")

# Define class names in the correct order
class_names = ['Normal', 'Malignant', 'Benign']

# Preprocess image function
def preprocess_image(img_path):
    """
    Preprocess the image to match the model's input requirements.
    """
    try:
        img = image.load_img(img_path, target_size=(224, 224))  # Resize to match the model input
        img_array = image.img_to_array(img)  # Convert to array
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        img_array /= 255.0  # Normalize to range [0, 1]
        return img_array
    except Exception as e:
        logger.error(f"Error during image preprocessing: {e}")
        raise

@app.route('/')
def home():
    """
    Render the HTML page for the app's main interface.
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle image upload and return prediction results.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    if model is None:
        return jsonify({"error": "Model could not be loaded"}), 500

    file = request.files['file']
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            file_path = temp_file.name
            file.save(file_path)

        # Preprocess the image
        processed_img = preprocess_image(file_path)

        # Predict with the model
        predictions = model.predict(processed_img)
        logger.info(f"Raw predictions: {predictions}")  # Log raw predictions for debugging

        # Extract prediction details
        predicted_class = np.argmax(predictions[0])  # Index of the highest probability
        confidence = float(predictions[0][predicted_class])  # Confidence of the prediction

        # Threshold for irrelevant images
        threshold = 0.5  # Adjust this threshold based on experimentation
        if confidence < threshold:
            predicted_label = "Non-relevant image"
        else:
            # Map the predicted class to the correct label
            predicted_label = class_names[predicted_class]

        # Debugging information
        logger.info(f"Predicted class index: {predicted_class}")
        logger.info(f"Predicted label: {predicted_label}")
        logger.info(f"Confidence: {confidence}")

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": "Prediction failed"}), 500
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)  # Clean up the temporary file

    return jsonify({
        'prediction': predicted_label,
        'confidence': round(confidence, 2)
    })

# Start Ngrok tunnel to expose the app
try:
    public_url = ngrok.connect(5000)
    logger.info(f" * Ngrok tunnel URL: {public_url}")
except Exception as e:
    logger.error(f"Ngrok error: {e}")
    public_url = None

if __name__ == '__main__':
    tf.get_logger().setLevel('ERROR')  # Suppress TensorFlow warnings
    app.run(port=5000)
