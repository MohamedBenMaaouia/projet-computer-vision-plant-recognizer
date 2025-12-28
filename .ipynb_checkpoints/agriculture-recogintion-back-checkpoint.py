from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np

app = Flask(__name__)


model = load_model("new_vgg16_fine_tuned.keras")


# Define a prediction route
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    image = Image.open(file.stream)

    prediction = model.predict(processed_image)

    # Assuming you want to return class predictions
    classes = ["jute", "wheat", "maize", "sugarcane", "rice"]
    predicted_class = classes[np.argmax(prediction)]

    return jsonify({"prediction": predicted_class})

if __name__ == "__main__":
    app.run(debug=True)
