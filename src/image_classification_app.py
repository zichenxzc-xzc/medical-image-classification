# Gradio web demo for chest X-ray classification
import gradio as gr
from ultralytics import YOLO

# load trained model (weights not included in this repo; train with src/train.py first)
model = YOLO('weights/best.pt')

# display names for the training folder names
CLASS_NAMES = {
    'class0': 'Aortic Enlargement',
    'class1': 'Atelectasis',
    'class2': 'Calcification',
    'class3': 'Cardiomegaly',
    'class4': 'Consolidation',
    'class5': 'ILD',
    'class6': 'Infiltration',
    'class7': 'Lung Opacity',
    'class8': 'Nodule/Mass',
    'class9': 'Other Lesion',
    'class10': 'Pleural Effusion',
    'class11': 'Pleural Thickening',
    'class12': 'Pneumothorax',
    'class13': 'Pulmonary Fibrosis',
    'normal': 'Normal (No Abnormality)'
}

def classify(image):
    if image is None:
        return None
    
    # inference
    results = model(image)
    
    # get prediction results
    probs = results[0].probs
    top1 = probs.top1
    top1_conf = float(probs.top1conf)
    top5 = probs.top5
    
    # model.names gives the class name for each index
    class_name = model.names[top1]
    name_name = CLASS_NAMES.get(class_name, class_name)
    
    # generate report
    report = f"## Prediction\n\n"
    report += f"### **{name_name}**\n"
    report += f"Confidence: **{top1_conf:.1%}**\n\n"
    report += f"---\n### Top-5 predictions:\n\n"
    
    for i, idx in enumerate(top5, 1):
        name = model.names[idx] #number -> folder name 
        n = CLASS_NAMES.get(name, name) #folder name ->readable name
        conf = float(probs.top5conf[i-1])
        report += f"{i}. {n} - {conf:.1%}\n"
    
    return report

# create Gradio interface
interface = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="numpy", label="Upload chest X-ray"),
    outputs=gr.Markdown(label="Report"),
    title="Chest X-Ray Classification (YOLOv8n-cls)",
    description="Upload a chest X-ray to classify it as normal or one of 14 thoracic findings.",
    theme="soft",
    allow_flagging="never"
)

if __name__ == "__main__":
    interface.launch(inbrowser=True) # opens http://localhost:7860
