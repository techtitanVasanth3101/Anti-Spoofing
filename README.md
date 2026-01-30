# Anti-Spoofing

A video fraudulence detector using a Siamese neural network to detect spoofing in videos.

## Features

- Upload videos via a web interface.
- Detect whether the video is genuine or spoofed using a trained Siamese neural network model.
- Simple and user-friendly web interface built with Flask and Bootstrap.

## Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   cd Anti-Spoofing-main
   ```

2. Create and activate a Python virtual environment:
   ```
   python -m venv myenv
   myenv\Scripts\activate   # On Windows
   source myenv/bin/activate  # On macOS/Linux
   ```

3. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Run the Flask application:
   ```
   python app.py
   ```

2. Open your web browser and go to `http://127.0.0.1:5000/`.

3. Upload a video file using the web interface.

4. The app will process the video and display whether it is genuine or spoofed.

## Model Details

- The project uses a Siamese neural network architecture implemented in TensorFlow/Keras.
- The model compares pairs of video frames to determine similarity and detect spoofing.
- The model architecture is defined in `neural network.py`.
- The trained model is saved as `model.h5` and loaded by the Flask app.
