import cv2
import torch
from ultralytics import YOLO
import numpy as np

# Load the YOLOv5 model
print("Loading YOLOv5 model...")
model = YOLO('yolov5s.pt')

# Set the model to evaluation mode
model.eval()

# Move model to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
model.to(device)

# Open the webcam
print("Opening camera...")
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Initialize confidence threshold
CONFIDENCE_THRESHOLD = 0.3  # Starting threshold
MIN_CONFIDENCE = 0.1       # Minimum threshold
MAX_CONFIDENCE = 0.9       # Maximum threshold
THRESHOLD_STEP = 0.05      # Step size for adjusting threshold

# Define gun-related class IDs in COCO dataset
GUN_CLASS_IDS = [67]  # pistol in COCO dataset

print("\nGun Detection Controls:")
print("Press 'q' to quit")
print("Press '+' to increase confidence threshold")
print("Press '-' to decrease confidence threshold")
print(f"Confidence threshold range: {MIN_CONFIDENCE:.1f} to {MAX_CONFIDENCE:.1f}")
print(f"Starting confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")

while True:
    # Read frame from webcam
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame")
        break

    # Run YOLOv5 inference
    results = model(frame, conf=CONFIDENCE_THRESHOLD)
    
    # Get the first result (since we're processing one frame at a time)
    result = results[0]
    
    # Get bounding boxes, confidence scores, and class IDs
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    
    # Create a copy of the frame for drawing
    display_frame = frame.copy()
    
    # Counter for detected guns
    gun_count = 0
    
    # Draw bounding boxes and labels only for guns
    for box, conf, class_id in zip(boxes, confidences, class_ids):
        if class_id in GUN_CLASS_IDS:
            gun_count += 1
            x1, y1, x2, y2 = map(int, box)
            
            # Draw bounding box with thickness based on confidence
            thickness = max(2, min(4, int(conf * 4)))
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), thickness)
            
            # Create text label with confidence
            label = f'Gun: {conf:.2f}'
            
            # Calculate text size
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Draw semi-transparent background for text
            cv2.rectangle(display_frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), (0, 0, 255), -1)
            
            # Draw text
            cv2.putText(display_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Draw confidence threshold and detection count on frame
    info_text = f"Confidence Threshold: {CONFIDENCE_THRESHOLD:.2f} | Detections: {gun_count}"
    cv2.putText(display_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Add help text
    help_text = "'+': Increase threshold | '-': Decrease threshold | 'q': Quit"
    cv2.putText(display_frame, help_text, (10, display_frame.shape[0] - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Display the frame
    cv2.imshow('Gun Detection', display_frame)
    
    # Handle key presses
    key = cv2.waitKey(1) & 0xFF
    
    # Quit if 'q' is pressed
    if key == ord('q'):
        break
    # Increase threshold if '+' is pressed
    elif key == ord('+') or key == ord('='):
        CONFIDENCE_THRESHOLD = min(MAX_CONFIDENCE, CONFIDENCE_THRESHOLD + THRESHOLD_STEP)
        print(f"Increased confidence threshold to: {CONFIDENCE_THRESHOLD:.2f}")
    # Decrease threshold if '-' is pressed
    elif key == ord('-') or key == ord('_'):
        CONFIDENCE_THRESHOLD = max(MIN_CONFIDENCE, CONFIDENCE_THRESHOLD - THRESHOLD_STEP)
        print(f"Decreased confidence threshold to: {CONFIDENCE_THRESHOLD:.2f}")

# Release resources
print("Closing camera and cleaning up...")
cap.release()
cv2.destroyAllWindows()