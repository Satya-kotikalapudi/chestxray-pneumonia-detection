from flask import Flask, render_template, request, redirect, url_for
from train_cnn import train_model
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import os

app = Flask(__name__)
model = train_model()

UPLOAD_FOLDER = 'static/uploads'
GRAPH_FOLDER = 'static/graphs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)

def generate_severity_graph(confidence):
    if confidence < 70:
        severity = 'Low'
    elif confidence < 90:
        severity = 'Moderate'
    else:
        severity = 'High'

    labels = ['Low', 'Moderate', 'High']
    values = [0, 0, 0]

    if severity == 'Low':
        values[0] = 1
    elif severity == 'Moderate':
        values[1] = 1
    else:
        values[2] = 1

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=['green', 'orange', 'red'])
    plt.title('Pneumonia Severity Level')
    plt.xlabel('Severity')
    plt.ylabel('Detected')
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_FOLDER, 'pneumonia_level.png'))
    plt.close()

def generate_normal_graph():
    labels = ['Healthy Lungs']
    values = [1]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=['blue'])
    plt.title('Normal Lung Condition')
    plt.xlabel('Condition')
    plt.ylabel('Detected')
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_FOLDER, 'normal_lungs.png'))
    plt.close()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        return redirect(url_for('check'))
    return render_template('login.html')

@app.route('/graphs')
def graphs():
    return render_template('graphs.html')

@app.route('/check', methods=['GET', 'POST'])
def check():
    prediction = ''
    severity = ''
    image_path = ''
    graph_path = None

    if request.method == 'POST':
        img_file = request.files['image']
        image_path = os.path.join(UPLOAD_FOLDER, img_file.filename)
        img_file.save(image_path)

        img = image.load_img(image_path, target_size=(64, 64))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        result = model.predict(img_array)[0][0]
        confidence = round(result * 100, 2) if result > 0.5 else round((1 - result) * 100, 2)

        if result > 0.5:
            if confidence < 70:
                severity = "Low infection"
            elif confidence < 90:
                severity = "Moderate infection"
            else:
                severity = "High infection"

            prediction = f"Pneumonia detected (Confidence: {confidence}%) — {severity}"

            if confidence > 70:
                generate_severity_graph(confidence)
                graph_path = 'graphs/pneumonia_level.png'
        else:
            prediction = f"Normal (Confidence: {confidence}%)"
            generate_normal_graph()
            graph_path = 'graphs/normal_lungs.png'

    return render_template('index.html',
                           prediction=prediction,
                           image_path=image_path,
                           graph_path=graph_path)

if __name__ == '__main__':
    app.run(debug=True)