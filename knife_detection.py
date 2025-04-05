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

# Set higher confidence threshold for better accuracy
CONFIDENCE_THRESHOLD = 0.5

# Define knife class ID (43 in COCO dataset)
KNIFE_CLASS_ID = 43

print("Starting knife detection. Press 'q' to quit...")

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
    
    # Draw bounding boxes and labels only for knives
    for box, conf, class_id in zip(boxes, confidences, class_ids):
        if class_id == KNIFE_CLASS_ID:
            x1, y1, x2, y2 = map(int, box)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # Create text label with confidence
            label = f'Knife: {conf:.2f}'
            
            # Calculate text size
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Draw semi-transparent background for text
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), (0, 0, 255), -1)
            
            # Draw text
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Display the frame
    cv2.imshow('Knife Detection', frame)
    
    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
print("Closing camera and cleaning up...")
cap.release()
cv2.destroyAllWindows() 