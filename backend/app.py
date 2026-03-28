from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os
import sys

print("🚀 Starting Flask application...")

app = Flask(__name__)
CORS(app)

# ----------------------------
# Load model and scaler safely
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, 'model', 'house_price_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')

print("📂 Model path:", MODEL_PATH)
print("📂 Scaler path:", SCALER_PATH)

try:
    with open(MODEL_PATH, 'rb') as model_file:
        model = pickle.load(model_file)
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Failed to load model:", e)
    sys.exit(1)

try:
    with open(SCALER_PATH, 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
    print("✅ Scaler loaded successfully")
except Exception as e:
    print("❌ Failed to load scaler:", e)
    sys.exit(1)

# ----------------------------
# Routes
# ----------------------------
@app.route('/')
def home():
    return "Flask backend is running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    features = np.array([[
        data['bedrooms'],
        data['bathrooms'],
        data['livingArea'],
        data['condition'],
        data['schoolsNearby']
    ]])

    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)[0]

    return jsonify({
        'predicted_price': round(prediction * 9, 2)
    })

# ----------------------------
# Run the app (NO SILENT MODE)
# ----------------------------
if __name__ == '__main__':
    print("✅ Flask server starting on http://127.0.0.1:5000")
    app.run(
        host='127.0.0.1',
        port=5000,
        debug=True,
        use_reloader=False
    )
