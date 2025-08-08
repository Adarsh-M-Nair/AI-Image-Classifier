import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

# Function to load the pre-trained MobileNetV2 model
# @st.cache_resource decorator caches the model so it's loaded only once
# across multiple reruns of the Streamlit app, improving performance.
@st.cache_resource
def load_model():
    """
    Loads the MobileNetV2 model with weights pre-trained on ImageNet.
    This function is cached by Streamlit to prevent reloading the model
    on every user interaction.
    """
    model = MobileNetV2(weights="imagenet")
    return model

def preprocess_image(image):
    """
    Preprocesses the input image for the MobileNetV2 model.
    Steps include:
    1. Converting PIL Image to a NumPy array.
    2. Resizing the image to 224x224 pixels (required input size for MobileNetV2).
    3. Applying MobileNetV2-specific preprocessing (scaling pixel values to [-1, 1]).
    4. Expanding dimensions to create a batch dimension (e.g., (224, 224, 3) -> (1, 224, 224, 3)).
    """
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)  # Very important for MobileNetV2
    img = np.expand_dims(img, axis=0) # Add batch dimension
    return img

def classify_image(model, image):
    """
    Classifies the given image using the loaded MobileNetV2 model.
    Args:
        model: The loaded MobileNetV2 Keras model.
        image: The PIL Image object to classify.
    Returns:
        A list of tuples containing (imagenet_id, label, score) for the top 3 predictions,
        or None if an error occurs during classification.
    """
    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        # Decode the predictions into human-readable labels
        # top=3 means it will return the top 3 most probable classes
        decoded_predictions = decode_predictions(predictions, top=3)[0]
        return decoded_predictions
    except Exception as e:
        # Display an error message to the user if classification fails
        st.error(f"Error Classifying Image: {str(e)}")
        return None

def main():
    """
    Main function to run the Streamlit application.
    Sets up the page configuration, handles file uploads,
    triggers classification, and displays results.
    """
    # Set Streamlit page configuration
    st.set_page_config(page_title="AI Image Classifier", page_icon="📸", layout="centered")

    st.title("AI Image Classifier")
    st.write("Upload an image and let AI tell you what it is!")

    # Load the model using the cached function
    model = load_model()

    # File uploader widget for image input
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"]) # Added jpeg type

    if uploaded_file is not None:
        # Open the uploaded image using PIL
        image = Image.open(uploaded_file)
        # Display the uploaded image
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Button to trigger image classification
        if st.button("Classify Image"):
            # Show a spinner while the image is being analyzed
            with st.spinner("Analyzing Image..."):
                predictions = classify_image(model, image)
                if predictions:
                    st.subheader("Predictions")
                    # Display each prediction with its label and confidence score
                    for _, label, score in predictions:
                        st.write(f"**{label.replace('_', ' ').title()}**: {score:.2%}") # Format label nicely

# Entry point for the Streamlit application
if __name__ == "__main__":
    main()
