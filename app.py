import gradio as gr
import tensorflow as tf
from PIL import Image
import numpy as np

# --- 1. Load the trained Keras model ---
# This script assumes the 'model.keras' file is in the same folder.
try:
    model = tf.keras.models.load_model('model.keras')
except Exception as e:
    print(f"Error loading model: {e}")
    # You can add a graceful exit or a dummy model here if needed
    model = None

# --- 2. Define the prediction function ---
# This function preprocesses the image and returns the prediction.
def predict_xray(img):
    if model is None:
        return "Model could not be loaded. Please check the logs."

    # Preprocess the image to match the model's input format
    img = img.resize((224, 224))
    img = img.convert('RGB')
    
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # The VGG16 model in your notebook has a Rescaling layer,
    # so we don't need to manually divide by 255.0.
    
    # Make a prediction
    prediction = model.predict(img_array)
    score = float(prediction[0][0])
    
    # Format the output for Gradio's Label component
    confidences = {'Normal': 1 - score, 'Pneumonia': score}
    return confidences

# --- 3. Create and launch the Gradio interface ---
iface = gr.Interface(
    fn=predict_xray,
    inputs=gr.Image(type="pil", label="Upload Chest X-ray Image"),
    outputs=gr.Label(num_top_classes=2, label="Diagnosis"),
    title="Chest X-ray Pneumonia Detector 🩺",
    description="Upload a chest X-ray image. The model will predict whether it is Normal or shows signs of Pneumonia.",
    allow_flagging="never"
)

# Launch the web application
iface.launch()