import os
from flask import Flask, request, render_template
from tensorflow import keras
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = keras.models.load_model("brain_tumor_final_model.h5")

class_names = ['meningioma', 'pituitary', 'notumor', 'glioma']

img_height = 168
img_width = 168


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")

    if not file or file.filename == "":
        return render_template("index.html", error="No file uploaded")

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = load_img(filepath, target_size=(img_height, img_width), color_mode ="grayscale")
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0]))

    result = class_names[predicted_index]

    return render_template(
        "index.html",
        prediction=result,
        confidence=round(confidence * 100, 2),
        image_path=filepath
    )


if __name__ == "__main__":
    app.run(debug=True)