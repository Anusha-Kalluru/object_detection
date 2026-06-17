from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import base64
from ultralytics import YOLO

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# YOLO SETUP & CONSTANTS
# =========================
model = YOLO("yolov8n.pt")
danger_objects = ["car", "bus", "truck", "motorcycle"]

# Distance estimation constants
# d = (W * F) / P
# W: real-world width in meters (approximate)
REAL_WORLD_WIDTHS = {
    "car": 2.0,
    "bus": 3.0,
    "truck": 3.0,
    "motorcycle": 0.8,
    "person": 0.5,
    "bicycle": 0.6,
    "stop sign": 0.6
}
FOCAL_LENGTH = 600 # assumed constant focal length in pixels

def estimate_distance(label, pixel_width):
    # Retrieve real-world width or default to 0.5 meters
    real_width = REAL_WORLD_WIDTHS.get(label, 0.5)
    if pixel_width == 0:
        return float('inf')
    return round((real_width * FOCAL_LENGTH) / pixel_width, 2)

def img_to_base64(img):
    """Encodes an OpenCV image to a base64 string."""
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

# =========================
# DIP FUNCTIONS
# =========================
def preprocessing(image):
    """
    1. Image Preprocessing Pipeline
    - Convert input image to grayscale
    - Apply Gaussian Blur for noise removal
    - Perform histogram equalization for contrast enhancement
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    equalized = cv2.equalizeHist(blurred)
    return equalized

def edge_detection(image):
    """
    2. Edge Detection
    - Implement Canny Edge Detection
    """
    edges = cv2.Canny(image, 100, 200)
    return edges

def segmentation(image):
    """
    3. Image Segmentation
    - Apply thresholding (binary segmentation)
    - Extract contours using OpenCV
    - Highlight segmented objects using bounding contours
    """
    # Assuming input is the equalized grayscale image
    _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Convert back to BGR so we can draw colored contours
    segmented_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(segmented_img, contours, -1, (0, 255, 0), 1)
    return segmented_img

def color_based_detection(image):
    """
    5. Color-Based Detection
    - Convert image to HSV color space
    - Detect red objects
    - Highlight detected regions
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Red has two ranges in HSV
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2
    
    # Highlight detected regions
    result = cv2.bitwise_and(image, image, mask=mask)
    return result

def histogram_analysis(image):
    """
    6. Histogram Analysis
    - Generate grayscale histogram of the image
    - Draw the plot on an image
    """
    # Calculate histogram for the grayscale image
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    
    hist_w = 512
    hist_h = 400
    hist_image = np.zeros((hist_h, hist_w, 3), dtype=np.uint8)
    
    # Normalize the histogram to fit in the image height
    cv2.normalize(hist, hist, alpha=0, beta=hist_h, norm_type=cv2.NORM_MINMAX)
    
    # Flatten the array from shape (256, 1) to (256,) so elements are scalars
    hist = hist.flatten()
    
    bin_w = int(round(hist_w / 256))
    for i in range(1, 256):
        cv2.line(hist_image, 
                 (bin_w * (i - 1), hist_h - int(hist[i-1])),
                 (bin_w * (i), hist_h - int(hist[i])),
                 (255, 255, 255), thickness=2)
                 
    return hist_image

# =========================
# DETECTION API
# =========================
@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Clone for drawing YOLO boxes
    yolo_frame = frame.copy()

    # YOLO Detection
    results = model(frame)
    all_detections = []

    for box in results[0].boxes:
        # Filter by confidence (> 0.5)
        confidence = float(box.conf[0])
        if confidence < 0.5:
            continue

        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        width = x2 - x1
        
        # Estimate Distance (already rounded to 2 decimals in function)
        distance = estimate_distance(label, width)

        # Warning logic: close vehicles
        is_warning = False
        if label in ["car", "bus", "truck", "motorcycle", "bicycle"] and distance < 2.0:
            is_warning = True

        # Draw box and label on yolo_frame for UI
        color = (0, 0, 255) if is_warning else (0, 255, 0)
        cv2.rectangle(yolo_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(yolo_frame, f"{label} {distance}m", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        all_detections.append({
            "label": label,
            "distance": distance,
            "confidence": round(confidence, 2),
            "warning": is_warning
        })

    # Sort detections: Priority to warnings, then by nearest distance
    all_detections.sort(key=lambda x: (not x["warning"], x["distance"]))

    # Limit to top 2-3 objects for clear speech
    top_detections = all_detections[:3]

    # Execute DIP Pipeline (Preprocessing, Edges, etc.)
    preprocessed_img = preprocessing(frame)
    edges_img = edge_detection(preprocessed_img)
    segmented_img = segmentation(preprocessed_img)
    color_img = color_based_detection(frame)
    hist_img = histogram_analysis(preprocessed_img)

    # Encode images to base64 for frontend
    images_base64 = {
        "original_yolo": img_to_base64(yolo_frame),
        "preprocessed": img_to_base64(preprocessed_img),
        "edges": img_to_base64(edges_img),
        "segmented": img_to_base64(segmented_img),
        "color": img_to_base64(color_img),
        "histogram": img_to_base64(hist_img)
    }

    # Count objects by label
    counts = {}
    for d in all_detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1

    return {
        "detections": top_detections,
        "images": images_base64,
        "counts": counts
    }

@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return {"error": "Invalid image file. Could not decode."}

        # Run YOLO detection
        results = model(frame)
        all_detections = []
        
        # Clone for drawing
        draw_frame = frame.copy()

        for box in results[0].boxes:
            confidence = float(box.conf[0])
            if confidence < 0.5: continue

            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            width = x2 - x1
            distance = estimate_distance(label, width)
            
            is_warning = label in ["car", "bus", "truck", "motorcycle", "bicycle"] and distance < 2.0
            
            all_detections.append({
                "label": label, 
                "distance": distance, 
                "confidence": round(confidence, 2),
                "warning": is_warning
            })

            # Draw on image
            color = (0, 0, 255) if is_warning else (0, 255, 0)
            cv2.rectangle(draw_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(draw_frame, f"{label} {distance}m", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Sort: warnings first, then distance
        all_detections.sort(key=lambda x: (not x["warning"], x["distance"]))

        # Count objects by label
        counts = {}
        for d in all_detections:
            counts[d["label"]] = counts.get(d["label"], 0) + 1

        return {
            "detections": all_detections[:5],
            "image": img_to_base64(draw_frame),
            "counts": counts
        }
    except Exception as e:
        return {"error": f"Internal Server Error: {str(e)}"}