import torch
import torch.nn as nn
import timm
from torchvision import transforms
from PIL import Image
import json
import gradio as gr
import os

# 1. Configuration & Path Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_PATH = './images'
MODEL_PATH = 'cattle_buffalo_dinov3.pth' # Ensure this matches your trained file
JSON_PATH = 'breed_info.json'

# 2. Get Class Names dynamically from your folders
class_names = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
NUM_CLASSES = len(class_names)

# 3. Load the Merged Knowledge Base
with open(JSON_PATH, 'r') as f:
    breed_data = json.load(f)

# 4. Rebuild DINOv3 Architecture
print(f"Loading DINOv3 with {NUM_CLASSES} classes...")
model = timm.create_model('vit_base_patch16_dinov3', pretrained=False, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model = model.to(device)
model.eval()

# 5. Image Preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def identify_livestock(image):
    if image is None:
        return "⚠️ Please capture or upload an image."

    # Process image
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
        
        breed_name = class_names[predicted_idx.item()]
        conf_score = confidence.item()

    # Advanced Error Check: Not Livestock/Uncertain
    if conf_score < 0.60:
        return f"❌ **Error:** Unrecognized subject (Confidence: {conf_score:.1%}). Please ensure the animal is centered."

    # Fetch Survival Architecture Details
    info = breed_data.get(breed_name, "Details not found in knowledge base.")
    
    result = f"## ✅ Identified: {breed_name} ({conf_score:.1%})\n\n"
    if isinstance(info, dict):
        for key, value in info.items():
            result += f"**{key.replace('_', ' ')}**: {value}\n\n"
    else:
        result += info
        
    return result

# 6. Gradio Mobile-Optimized Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🐄 AgroYield")
    gr.Markdown("Identify breeds and view survival advantages using DINOv3 Vision.")
    
    with gr.Row():
        # 'webcam' source triggers the mobile camera UI
        input_img = gr.Image(type="pil", sources=["webcam", "upload"], label="Capture Animal")
        output_md = gr.Markdown(label="Breed Insights")
    
    submit_btn = gr.Button("Analyze Breed", variant="primary")
    submit_btn.click(fn=identify_livestock, inputs=input_img, outputs=output_md)

# Launch with 'share=True' to get the public mobile link
demo.launch(share=True)