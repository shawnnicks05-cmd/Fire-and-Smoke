1. Project Title

   Real-Time Fire and Smoke Detection Using Computer Vision

2. Project Description

   Problem

   Fire can spread quickly, especially when it is not noticed immediately. Regular fire alarms usually depend on smoke or heat reaching a physical sensor. A camera-based system could help detect visible fire or smoke from an area being monitored.

   Main Objective

   The main objective of this project is to develop a real-time Computer Vision system that can detect possible fire and smoke using image processing techniques without relying on pretrained object detection models.

   Expected Output

   The system will analyze the video and display the detection results on the screen. When possible fire or smoke is detected, the system will:

   - Mark the detected fire or smoke region on the video.
   - Show a warning such as "Fire Detected" or "Smoke Detected."
   - Trigger an alert when possible fire or smoke is detected.

   Intended Application or Users

   The system can be used as an additional monitoring tool for places such as:

   - Houses
   - Schools
   - Offices
   - Warehouses
   - Other areas with CCTV cameras

   It can help security personnel, building owners, or other users monitor an area for possible signs of fire or smoke.

3. Proposed Project Pipeline

   Video Acquisition

   Capture live video using a webcam or CCTV camera, or use existing recorded videos containing fire and smoke.

   Preprocessing

   Resize the video frames, reduce image noise, and convert images into suitable color spaces such as HSV or grayscale for further processing.

   Fire Detection

   Apply color-based segmentation to identify regions containing possible fire colors, such as red, orange, and yellow. Analyze the movement and changes in these regions across consecutive frames to help distinguish fire from other objects with similar colors.

   Smoke Detection

   Apply grayscale analysis, motion detection, and image processing techniques to identify possible smoke regions based on their appearance, movement, and changes over time.

   Detection Verification

   Analyze the size, shape, movement, and persistence of detected regions across multiple frames to reduce incorrect detections.

   Output and Visualization

   Display the processed video with bounding boxes around possible fire or smoke regions and show the corresponding detection labels.

   Alert

   If possible fire or smoke is detected and verified, display a warning message or activate an audible alarm to notify the user.

   Simple Pipeline

   Camera/Video → Preprocessing → Fire and Smoke Analysis → Detection Verification → Output and Visualization → Warning/Alert

4. Proposed Technologies

   - Python – Main programming language.
   - OpenCV – Video processing and fire and smoke detection.
   - NumPy – Image processing and numerical operations.
   - Tkinter (Optional) – Graphical user interface.
   - Pygame (Optional) – Audible warning system.
