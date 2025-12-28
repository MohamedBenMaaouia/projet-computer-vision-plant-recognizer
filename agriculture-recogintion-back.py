from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image
from flask_cors import CORS
import io
from PIL import Image

app = Flask(__name__)
CORS(app)

# Load the model
model = load_model('new_vgg16_fine_tuned.keras')

# Define class labels
class_labels = ['jute', 'wheat', 'maize', 'sugarcane', 'rice']

@app.route('/predict', methods=['POST'])
def predict():
    # Get the image file from the request
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    # Read the image file
    img = Image.open(io.BytesIO(file.read()))
    img = img.resize((224, 224))  # Resize image to match model input
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Make predictions
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)
    predicted_class_label = class_labels[predicted_class_index[0]]

    print(f"Predicted class: {predicted_class_label}")
    return jsonify({"predicted_class": predicted_class_label})

if __name__ == '__main__':
    app.run(port=5000)  # Change to port 5000
