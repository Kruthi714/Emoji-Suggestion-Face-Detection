import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load the trained model
model = load_model('models/emotion_recognition_model.h5')

emoji_mapping = {
  0: '😠',  # Angry
  1: '🤢',  # Disgust
  2: '😨',  # Fear
  3: '😊',  # Happy
  4: '😢',  # Sad
  5: '😲',  # Surprise
  6: '😐',  # Neutral
}

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/process_image', methods=['POST'])
def process_image():
    try:
        data = request.get_json()
        image_data = data['image']
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        image_np = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized_img = cv2.resize(gray, (48, 48))
        reshaped_img = np.reshape(resized_img, (1, 48, 48, 1))
        reshaped_img = reshaped_img / 255.0

        prediction = model.predict(reshaped_img)
        predicted_label = int(np.argmax(prediction))
        emoji = emoji_mapping[predicted_label]
        return jsonify({'emoji': emoji})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
