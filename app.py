import gradio as gr
from PIL import Image
from ultralytics import YOLO
import os
import json

# Model paths for both YOLOv8n and YOLOv8s - using local models
MODEL_PATHS = {
    "YOLOv8n": "yolov8n.pt",
    "YOLOv8s": "yolov8s.pt"
}

# Load models
models = {}
available_models = []

for model_name, model_path in MODEL_PATHS.items():
    if os.path.exists(model_path):
        try:
            models[model_name] = YOLO(model_path)
            available_models.append(model_name)
            print(f"✅ Loaded {model_name} model: {model_path}")
        except Exception as e:
            print(f"❌ Failed to load {model_name} model: {e}")
    else:
        print(f"⚠️ {model_name} model not found: {model_path}")

# Fallback to default model if no models found
if not available_models:
    print("⚠️ No models found in the specified paths")
    # Try to use default models as fallback
    try:
        models["YOLOv8n"] = YOLO("yolov8n.pt")
        available_models.append("YOLOv8n")
        print("✅ Loaded fallback YOLOv8n model")
    except Exception as e:
        print(f"❌ Failed to load fallback model: {e}")

# Since we're using base YOLO models, we'll use COCO classes
# These models can detect general objects, not specifically underwater creatures
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

def get_model_performance():
    """Get performance metrics for available models"""
    performance_info = {}
    
    for model_name in available_models:
        if model_name.startswith("Default"):
            performance_info[model_name] = "Default COCO model (not trained on underwater data)"
        else:
            # Try to read performance from validation results
            if "YOLOv8n" in model_name:
                results_file = "../yolov8n/runs/detect_val/results.csv"
            elif "YOLOv8s" in model_name:
                results_file = "../yolov8s/runs/detect_val/results.csv"
            else:
                results_file = None
            
            if results_file and os.path.exists(results_file):
                try:
                    import pandas as pd
                    df = pd.read_csv(results_file)
                    if not df.empty:
                        last_row = df.iloc[-1]
                        map50 = last_row.get('metrics/mAP50(B)', last_row.get('metrics/mAP50', 'N/A'))
                        performance_info[model_name] = f"mAP50: {map50:.3f}"
                    else:
                        performance_info[model_name] = "Training completed"
                except:
                    performance_info[model_name] = "Training completed"
            else:
                performance_info[model_name] = "Training completed"
    
    return performance_info

# Get model performance info
model_performance = get_model_performance()

# Create model selection with performance info and mapping
model_choices = []
display_to_key = {}
for model_name in available_models:
    perf_info = model_performance.get(model_name, "")
    display_name = f"{model_name} ({perf_info})" if perf_info else model_name
    model_choices.append(display_name)
    display_to_key[display_name] = model_name  # Map display name to model key

def detect_objects(image, model_choice, confidence_threshold=0.25):
    if image is None:
        return None, "Please upload an image"
    # Use the mapping to get the actual model key
    model_key = display_to_key.get(model_choice, None)
    if model_key not in models:
        return None, f"Model {model_choice} not available"
    model = models[model_key]
    # Run detection with custom confidence threshold
    results = model(image, conf=confidence_threshold)
    # Get annotated image
    annotated = results[0].plot()
    # Get detection information
    detections = results[0]
    detection_info = []
    if detections.boxes is not None:
        for box in detections.boxes:
            if box.conf is not None and box.cls is not None:
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                # Handle class names based on model type
                if model_key.startswith("Default"):
                    class_name = f"Object_{class_id}"
                else:
                    class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"class_{class_id}"
                detection_info.append(f"{class_name}: {confidence:.2f}")
    detection_text = "\n".join(detection_info) if detection_info else "No objects detected"
    return Image.fromarray(annotated), detection_text

# Create Gradio interface
iface = gr.Interface(
    fn=detect_objects,
    inputs=[
        gr.Image(type="pil", label="Upload Underwater Image"),
        gr.Dropdown(
            choices=model_choices,
            value=model_choices[0] if model_choices else None,
            label="Select Model",
            info="Choose the best performing model for your needs"
        ),
        gr.Slider(
            minimum=0.1, 
            maximum=1.0, 
            value=0.25, 
            step=0.05,
            label="Confidence Threshold",
            info="Adjust detection sensitivity"
        )
    ],
    outputs=[
        gr.Image(type="pil", label="Detection Results"),
        gr.Textbox(label="Detected Objects", lines=5)
    ],
    title="� Object Detection - YOLOv8 Model Comparison",
    description=f"Compare detection results using different YOLOv8 models. Available models: {', '.join(available_models)}. Can detect various objects from the COCO dataset.",
    examples=[
        ["../yolov8n/test/images/IMG_2289_jpeg_jpg.rf.fe2a7a149e7b11f2313f5a7b30386e85.jpg", model_choices[0] if model_choices else None, 0.25],
        ["../yolov8n/test/images/IMG_2301_jpeg_jpg.rf.2c19ae5efbd1f8611b5578125f001695.jpg", model_choices[0] if model_choices else None, 0.3],
    ],
    theme=gr.themes.Soft(),
    css="""
    .gradio-container {
        max-width: 1200px;
        margin: auto;
    }
    """
)

if __name__ == "__main__":
    print("� Starting YOLOv8 Object Detection App")
    print(f"📁 Available models: {available_models}")
    print(f"🎯 Total COCO classes supported: {len(COCO_CLASSES)}")
    print("📊 Model Performance:")
    for model, perf in model_performance.items():
        print(f"   {model}: {perf}")
    iface.launch(share=True, debug=True) 