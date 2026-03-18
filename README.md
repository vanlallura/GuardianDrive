🚗 GuardianDrive: Real-Time Driver Monitoring System (DMS)
GuardianDrive is an AI-powered safety application designed to prevent road accidents by monitoring driver state in real-time. By leveraging Computer Vision and Deep Learning, the system detects signs of fatigue (drowsiness and yawning) and distracted driving (head pose deviation).

🌟 Key Features
Drowsiness Detection: Calculates Eye Aspect Ratio (EAR) using MediaPipe Face Mesh to detect prolonged eye closure.

Yawn Recognition: Employs a Convolutional Neural Network (CNN) trained in TensorFlow to identify yawning patterns through Mouth ROI analysis.

Head Pose Estimation: Uses Perspective-n-Point (PnP) geometry to track head orientation (Pitch and Yaw) to detect when a driver is distracted.

Temporal Smoothing: Uses a deque buffer to prevent "flickering" alerts and ensure high reliability.

Real-time Alert System: Triggers an audible alarm and visual UI overlay when critical drowsiness is detected.

🛠️ Tech Stack
Language: Python 3.x

Computer Vision: OpenCV, MediaPipe

Deep Learning: TensorFlow / Keras

Math & Logic: NumPy, Scipy

Hardware: Standard Webcam (optimizable for Infrared/NIR sensors)

📐 How It Works
1. Eye Aspect Ratio (EAR)
The system tracks specific landmarks around the eyes. The EAR is calculated as:
        EAR = (||p2 - p6|| + ||p3 - p5||) / 2||p1 - p4||

When the ratio drops below a calibrated threshold for a sustained period, the drowsiness alert is triggered.

2. Yawn Detection (CNN)The mouth region is cropped and preprocessed into a 64x64 grayscale image, which is then fed into a pre-trained Keras model to classify "Yawning" vs "Natural" states.

3. Head Pose EstimationBy mapping 2D image points to a 3D generic face model, the system solves the PnP problem to calculate rotation angles. If the driver's head turns significantly away from the center (e.g., looking down at a phone), the system flags a "distracted" state.

Prerequisites
Python 3.10+
Webcam

Installation
1. Clone the repository:
https://github.com/vanlallura/GuardianDrive.git
2. Install dependencies:
pip install -r requirements.txt

Running the System
python driver_monitor.py

Future Roadmap
1. C++ Migration: Porting the core logic to C++ for better performance
2. Emotion Analysis: Adding stress detection based on micro-expression analysis.
