from flask import Flask, request, jsonify, send_from_directory
import pickle
import numpy as np
import os

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return send_from_directory('templates', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        sqft = float(data['sqft'])
        bedrooms = float(data.get('bedrooms', 3))

        if sqft <= 0 or sqft > 20000:
            return jsonify({'error': 'Square footage must be between 1 and 20,000'}), 400
        if bedrooms < 1 or bedrooms > 20:
            return jsonify({'error': 'Bedrooms must be between 1 and 20'}), 400

        features = np.array([[sqft, bedrooms]])
        prediction = max(model.predict(features)[0], 50000)

        low  = round(prediction * 0.90, 2)
        high = round(prediction * 1.10, 2)

        return jsonify({
            'price': round(prediction, 2),
            'range_low': low,
            'range_high': high
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)