
# Flask API for Traffic Congestion Prediction
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Load models (in production, load once at startup)
city_models = {}
for city in ['Mumbai', 'Nashik', 'Nagpur', 'Pune']:
    try:
        city_models[city] = joblib.load(f'models/best_model_{city}.pkl')
    except:
        pass

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        # Validate input
        required_fields = ['date', 'time', 'city', 'area', 'vehicles']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400

        # Get model for city
        city = data['city']
        if city not in city_models:
            return jsonify({'error': f'No model available for {city}'}), 400

        # Prepare input (similar to predictor.preprocess_input)
        # ... preprocessing code here ...

        # Make prediction
        model = city_models[city]
        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0]

        return jsonify({
            'city': city,
            'congestion_level': 'High' if prediction == 1 else 'Low',
            'probability_high': float(probability[1]),
            'probability_low': float(probability[0]),
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'models_loaded': list(city_models.keys())})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
