import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import pygame
from datetime import datetime
from handling_email import handle_violation
import logging
import traceback
from PIL import Image
import io
import base64

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30, n_init=3, nn_budget=100)

# Initialize YOLO model
yolo_model = YOLO("yolo8s.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30, n_init=3, nn_budget=100)

# Initialize pygame mixer for sound playback
pygame.mixer.init()

# Load alarm sound
alarm_sound = pygame.mixer.Sound("alarm.wav")

# ROI variables
roi = []
roi_defined = False

# Define required PPE items
required_ppe_items = {'helmet', 'gloves', 'safety vest', 'glasses', 'shoes'}

# Constants
PERSON_CONFIDENCE_THRESHOLD = 0.7
MIN_PPE_SIZE_RATIO = 0.005
PERSON_VISIBILITY_THRESHOLD = 0.7
PERSON_MIN_AREA = 10000
PPE_CONFIDENCE_THRESHOLD = 0.3
GLOVES_CONFIDENCE_THRESHOLD = 0.2
SHOES_CONFIDENCE_THRESHOLD = 0.2
VIOLATION_THRESHOLD = 5
LOWER_BODY_VISIBILITY_THRESHOLD = 0.3

# Initialize set to keep track of processed person IDs
processed_ids = set()

# Dictionary to keep track of potential violations
violation_counter = {}

def handle_mouse_event(event, x, y, flags, param):
    global roi, roi_defined
    if event == cv2.EVENT_LBUTTONDOWN:
        roi.append((x, y))
        if len(roi) >= 3:
            roi = correct_polygon(roi)
            roi_defined = True
    elif event == cv2.EVENT_RBUTTONDOWN:
        roi = []
        roi_defined = False

def correct_polygon(points):
    hull = cv2.convexHull(np.array(points))
    return [tuple(point[0]) for point in hull]

def point_inside_polygon(point, polygon):
    return cv2.pointPolygonTest(np.array(polygon), point, False) >= 0

def check_ppe(detections, person_bbox):
    detected_items = set()
    x1, y1, x2, y2 = person_bbox
    debug_info = []
    lower_body_visible = (y2 - y1) * LOWER_BODY_VISIBILITY_THRESHOLD <= (y2 - ((y1 + y2) / 2))
    person_area = (x2 - x1) * (y2 - y1)

    shoe_detections = []

    for detection in detections:
        bbox = detection.boxes.xyxy[0].tolist()
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = map(int, bbox)
        conf = detection.boxes.conf[0].item()
        class_name = yolo_model.names[int(detection.boxes.cls[0])]

        if class_name.lower() in required_ppe_items:
            threshold = GLOVES_CONFIDENCE_THRESHOLD if class_name.lower() == 'gloves' else (
                SHOES_CONFIDENCE_THRESHOLD if class_name.lower() == 'shoes' else PPE_CONFIDENCE_THRESHOLD
            )
            
            ppe_area = (bbox_xmax - bbox_xmin) * (bbox_ymax - bbox_ymin)
            ppe_size_ratio = ppe_area / person_area

            if conf > threshold:
                if (max(x1, bbox_xmin) < min(x2, bbox_xmax) and max(y1, bbox_ymin) < min(y2, bbox_ymax) and
                    ppe_size_ratio > MIN_PPE_SIZE_RATIO):
                    if class_name.lower() != 'shoes' or lower_body_visible:
                        detected_items.add(class_name.lower())
                        debug_info.append(f"{class_name}: Detected - Conf={conf:.2f}, Size ratio={ppe_size_ratio:.4f}")
                    
                    if class_name.lower() == 'shoes':
                        shoe_detections.append((conf, ppe_size_ratio, bbox))
                else:
                    debug_info.append(f"{class_name}: Rejected - Conf={conf:.2f}, Size ratio={ppe_size_ratio:.4f}")
            else:
                debug_info.append(f"{class_name}: Low confidence - Conf={conf:.2f}")

    if lower_body_visible:
        if shoe_detections:
            shoe_detections.sort(key=lambda x: x[0], reverse=True)
            best_shoe_detection = shoe_detections[0]
            debug_info.append(f"Best shoe detection - Conf={best_shoe_detection[0]:.2f}, "
                              f"Size ratio={best_shoe_detection[1]:.4f}")
            detected_items.add('shoes')
        else:
            debug_info.append("No valid shoe detections")
    else:
        debug_info.append("Shoes: Not checked - Lower body not visible")

    missing_items = required_ppe_items - detected_items
    if not lower_body_visible and 'shoes' in missing_items:
        missing_items.remove('shoes')

    return list(missing_items), len(detected_items), debug_info, lower_body_visible, shoe_detections

def process_violation(frame, y1, y2, x1, x2, track_id, missing_items):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    violation_frame = frame[y1:y2, x1:x2].copy()
    logger.info(f"Processing violation for track_id {track_id} at {timestamp}")
    logger.debug(f"Violation frame shape: {violation_frame.shape}")

    # Convert BGR to RGB
    violation_frame_rgb = cv2.cvtColor(violation_frame, cv2.COLOR_BGR2RGB)
    
    # Convert numpy array to PIL Image
    pil_image = Image.fromarray(violation_frame_rgb)

    # Convert PIL Image to base64-encoded string
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format='JPEG')
    img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

    try:
        handle_violation(img_base64, timestamp, track_id, missing_items)
        logger.info(f"Violation handled successfully for track_id {track_id}")
    except Exception as e:
        logger.error(f"Failed to handle violation for track_id {track_id}: {str(e)}")
        logger.error(traceback.format_exc())

def main():
    cv2.namedWindow('PPE Compliance')
    cv2.setMouseCallback('PPE Compliance', handle_mouse_event)

    video_path = "test2.mp4"  # Replace with your video file path
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if len(roi) > 1:
            cv2.polylines(frame, [np.array(roi)], True, (0, 255, 0), 2)

        results = yolo_model(frame)

        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf.item()
                cls = box.cls.item()
                if cls == 0 and conf > PERSON_CONFIDENCE_THRESHOLD:
                    area = (x2 - x1) * (y2 - y1)
                    if area > PERSON_MIN_AREA:
                        detections.append(([x1, y1, x2 - x1, y2 - y1], conf, 0))

        tracks = tracker.update_tracks(detections, frame=frame)

        person_processed = False

        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            track_id = track.track_id
            bbox = track.to_tlbr()
            x1, y1, x2, y2 = map(int, bbox)
            
            person_height = y2 - y1
            visible_height = min(frame.shape[0] - y1, person_height)
            visibility_ratio = visible_height / person_height

            if (roi_defined and 
                all(point_inside_polygon((x, y), roi) for x, y in [(x1, y1), (x2, y2)]) and
                visibility_ratio >= PERSON_VISIBILITY_THRESHOLD and
                not person_processed):
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                missing_items, detected_count, debug_info, lower_body_visible, shoe_detections = check_ppe(results, bbox)
                
                if missing_items:
                    if track_id not in violation_counter:
                        violation_counter[track_id] = 1
                    else:
                        violation_counter[track_id] += 1

                    if violation_counter[track_id] >= VIOLATION_THRESHOLD:
                        cv2.putText(frame, f"Missing: {', '.join(missing_items)}", (x1, y1 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
                        if track_id not in processed_ids:
                            process_violation(frame, y1, y2, x1, x2, track_id, missing_items)
            
                            alarm_sound.play()
                            
                            processed_ids.add(track_id)
                else:
                    violation_counter[track_id] = 0
                    cv2.putText(frame, "All PPE detected", (x1, y1 - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                cv2.putText(frame, f"PPE: {detected_count}/{len(required_ppe_items)}", (x1, y1 - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                lower_body_status = "Lower body visible" if lower_body_visible else "Lower body not visible"
                cv2.putText(frame, lower_body_status, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                for i, info in enumerate(debug_info):
                    cv2.putText(frame, info, (10, 100 + i*20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                for _, _, shoe_bbox in shoe_detections:
                    sx1, sy1, sx2, sy2 = map(int, shoe_bbox)
                    cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 255), 2)
                
                person_processed = True

        if not roi_defined:
            cv2.putText(frame, "Left-click: Add ROI point | Right-click: Clear ROI", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Right-click: Clear ROI", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        roi_status = "ROI: Defined" if roi_defined else "ROI: Not defined"
        cv2.putText(frame, roi_status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("PPE Compliance", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()