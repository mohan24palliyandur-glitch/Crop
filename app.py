import streamlit as st
import numpy as np
from PIL import Image

# Simple dashboard to display NDVI and sensor data

def compute_ndvi(image_input):
    """
    Improved NDVI computation that returns both display image and raw NDVI values
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('RGB')
    else:
        img = Image.open(image_input).convert('RGB')
    
    img_np = np.array(img).astype(float)
    # Use actual RGB channels for better differentiation
    red = img_np[:, :, 0]
    nir = img_np[:, :, 1]  # Using green channel as proxy for NIR
    
    # Compute NDVI
    ndvi = (nir - red) / (nir + red + 1e-5)
    
    # Store raw NDVI values for analysis
    raw_ndvi = ndvi
    
    # Normalize for display
    ndvi_img = ((ndvi - ndvi.min()) / (ndvi.max() - ndvi.min()) * 255).astype(np.uint8)
    ndvi_img = Image.fromarray(ndvi_img)
    
    return ndvi_img, raw_ndvi

class DummyLSTMModel:
    def predict(self, x):
        return np.array([[0.65]])  # Dummy risk value

class ImprovedCNNModel:
    def predict(self, ndvi_data):
        """
        Make prediction based on actual NDVI values
        """
        # Use mean NDVI as a simple metric
        mean_ndvi = np.mean(ndvi_data)
        
        # Generate different predictions based on NDVI values
        if mean_ndvi > 0.3:
            return np.array([[0.8, 0.2]])  # Likely healthy
        elif mean_ndvi > 0:
            return np.array([[0.5, 0.5]])  # Moderate health
        else:
            return np.array([[0.2, 0.8]])  # Likely diseased

def display_dashboard():
    st.title("AI-Powered Crop Health Monitoring")

    # Display NDVI Image
    st.header("NDVI Image")
    
    uploaded_file = st.file_uploader("Choose a hyperspectral image...", type=['jpg', 'png'])
    
    ndvi_img = None
    raw_ndvi = None
    
    if uploaded_file is not None:
        ndvi_img, raw_ndvi = compute_ndvi(uploaded_file)
        st.image(ndvi_img, caption="NDVI Map", use_column_width=True)
        
        # Display NDVI statistics
        st.write("NDVI Statistics:")
        st.write(f"Mean NDVI: {np.mean(raw_ndvi):.3f}")
        st.write(f"Max NDVI: {np.max(raw_ndvi):.3f}")
        st.write(f"Min NDVI: {np.min(raw_ndvi):.3f}")
    else:
        st.info("Please upload an image to see the NDVI analysis")
    
    # Display sensor data
    st.header("Sensor Data")
    # Example: create a dummy DataFrame for demonstration
    import pandas as pd
    df = pd.DataFrame({
        'Sensor': ['Temperature', 'Humidity', 'Soil Moisture'],
        'Value': [25.3, 60, 0.32]
    })
    st.write(df)

    # Display pest risk prediction
    lstm_model = DummyLSTMModel()
    sensor_time_series = np.array([[25.3, 60, 0.32]])  # Example input

    pest_risk = lstm_model.predict(sensor_time_series)
    st.header("Pest Risk Prediction")
    st.write(f"Pest risk: {pest_risk[0][0]}")

    if pest_risk[0][0] > 0.7:
        st.warning("High Pest Risk - Action Needed!")

    # Display prediction from CNN Model only if an image was uploaded
    if raw_ndvi is not None:
        cnn_model = ImprovedCNNModel()
        disease_prediction = cnn_model.predict(raw_ndvi)
        health_score = disease_prediction[0][0]
        disease_class = "Healthy" if health_score >= 0.5 else "Diseased"
        
        st.header("Crop Health Prediction")
        st.write(f"Predicted Crop Health: {disease_class}")
        st.write(f"Health Score: {health_score:.2f}")
        
        # Add a color-coded health indicator
        if health_score >= 0.7:
            st.success("Good crop health")
        elif health_score >= 0.4:
            st.warning("Moderate crop health - Monitor closely")
        else:
            st.error("Poor crop health - Immediate attention needed")
    else:
        st.header("Crop Health Prediction")
        st.info("Upload an image to see crop health prediction")

if __name__ == "__main__":
    display_dashboard()
