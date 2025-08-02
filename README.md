# Automated PPE Compliance Monitoring System

This project provides a real-time solution for monitoring Personal Protective Equipment (PPE) compliance in a designated area using computer vision. It leverages object detection and tracking to identify individuals and verify if they are wearing the required safety gear. When a violation is detected, the system triggers an audible alarm and sends an email notification with an image of the violation.

## How It Works

The system processes a video stream (from a file or a live camera) and performs the following steps:

1.  **Region of Interest (ROI):** The user can define a polygonal Region of Interest on the video frame. The system will only monitor individuals within this defined area.
2.  **Person Detection:** The [YOLOv8](https://github.com/ultralytics/ultralytics) model is used to detect people in each frame.
3.  **Person Tracking:** The [DeepSORT](https://github.com/levan92/deep_sort_realtime) algorithm is employed to track detected individuals across frames, assigning a unique ID to each person.
4.  **PPE Detection:** For each tracked person within the ROI, the YOLOv8 model also detects various PPE items, including helmets, safety vests, gloves, glasses, and shoes.
5.  **Violation Check:** The system checks if a tracked person is missing any of the required PPE items. It includes logic to handle partially visible individuals (e.g., not checking for safety shoes if the lower body is not visible).
6.  **Violation Handling:** If a person is consistently non-compliant for a set number of frames (to avoid false positives), the system:
    *   Plays an audible alarm sound.
    *   Captures a snapshot of the person.
    *   Sends an email notification to a configured address, with the snapshot attached as evidence of the violation.

## Features

-   **Real-time Detection & Tracking:** Utilizes YOLOv8 and DeepSORT for robust and fast performance.
-   **Configurable ROI:** Easily define the specific area to monitor with mouse clicks.
-   **Comprehensive PPE Check:** Verifies a customizable list of required PPE items.
-   **Smart Violation Logic:** Includes a violation threshold to prevent false alarms and handles cases of partial visibility.
-   **Automated Alerts:** Provides immediate feedback through an audible alarm and detailed email notifications.
-   **Secure Credential Management:** Uses a `.env` file to securely manage email credentials.

## Project Structure
├── main.py # Main script for video processing and detection
├── testing_email.py # Module for handling email notifications
├── alarm.wav # Alarm sound file
├── yolo8s.pt # Pre-trained YOLOv8 model weights
├── requirements.txt # List of Python dependencies
└── .env # Environment variables for configuration (to be created)


## Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <your-repository-directory>
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```
    If a `requirements.txt` file is not available, install the packages manually:
    ```bash
    pip install opencv-python numpy ultralytics deep-sort-realtime pygame python-dotenv pillow
    ```

3.  **Download Assets:**
    *   Download the YOLOv8 model weights (`yolo8s.pt`) from the [Ultralytics release page](https://github.com/ultralytics/ultralytics/releases) and place it in the project root.
    *   Ensure you have an `alarm.wav` sound file in the project root. You can use your own or find one online.

4.  **Set up Environment Variables:**
    Create a file named `.env` in the root of the project directory and add your email credentials for sending violation notifications. **Note:** It is highly recommended to use a Google App Password if you are using a Gmail account with 2-Factor Authentication enabled.

    ```ini
    SENDER_EMAIL=your_email@gmail.com
    SENDER_PASSWORD=your_app_password
    ```

## Usage

1.  **Configure the Video Source:**
    In `main.py`, modify the `video_path` variable to point to your video file or camera feed.
    ```python
    # In main.py
    video_path = "test2.mp4"  # Change to your video file or 0 for webcam
    ```

2.  **Run the application:**
    ```bash
    python main.py
    ```

3.  **Operating the System:**
    *   The application window will appear.
    *   **Define ROI:** Left-click on the video to add points for the Region of Interest polygon. You need at least 3 points.
    *   **Clear ROI:** Right-click to clear the current ROI and start over.
    *   **Quit:** Press the 'q' key to stop the application.

## Configuration

You can fine-tune the system's performance by adjusting the constants at the beginning of the `main.py` script.

-   `required_ppe_items`: A set containing the names of required PPE classes (must match the names in your YOLO model).
-   `PERSON_CONFIDENCE_THRESHOLD`: Minimum confidence score to consider a detection as a person.
-   `PPE_CONFIDENCE_THRESHOLD`: Minimum confidence score for most PPE items.
-   `VIOLATION_THRESHOLD`: Number of consecutive frames a person must be in violation before an alert is triggered.
-   `PERSON_MIN_AREA`: Minimum pixel area for a detected person to be processed, filtering out small/distant detections.
