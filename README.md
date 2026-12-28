# Chest X-Ray Classification with YOLOv8n-cls

Classifies chest X-rays from the VinDr-CXR dataset as normal or one of 14 thoracic findings,
using a YOLOv8n-cls model trained with Ultralytics.
A self-directed learning project completed during my internship at Huiying Medical Technology, summer 2026, following my [object detection project](https://github.com/zichenxzc-xzc/medical-image-object-detection).

![Training curves](results/results.png)

## Overview
- **Task:** single-label image classification, 15 classes (14 findings + normal)
- **Data:** VinDr-CXR converted from detection labels: 13,500 train / 1,500 val images. Each image is labeled by its **first** annotated findings; images with no findings are "normal"
- **Model:** YOLOv8n-cls (ImageNet-pretrained), 224x224, SGD, lr0=0.01, 50 epochs
- **Training time:** 22 min on a single GPU

## Results (validation set, 1,500 images)
| Metric | Value|
|---|---|
|Top-1 accuracy | 81.1%|
|Top-5 accuracy | 95.3%|
|Accuracy on normal images (1,066) | 99.0%|
|Accuracy on abnormal images (434) | 37.1%|

**Takeaways:**
- **Class imbalance dominates:** 71% of images are normal, so always predicting "normal" would already score 71%. The model separates normal from abnormal well, but telling findings apart is much harder.
- **Most common confusion:** aortic enlargement vs cardiomegaly. Both change the outline of the heart, so this is clinically reasonable.
- **Rare classes** (atelectasis, pneumothorax, calcification) have very few examples after first-finding labeling, so the model rarely predicts them.
- **Next steps:** class-weighted loss or oversampling, multi-label classification (one image can have several findings), and higher input resolution.

![Confusion matrix](results/confusion_matrix.png)

### Class folder names
| Folder | Finding | Folder | Finding |
|---|---|---|---|
| class0 | Aortic enlargement | class8 | Nodule/Mass |
| class1 | Atelectasis | class9 | Other lesion |
| class2 | Calcification | class10 | Pleural effusion |
| class3 | Cardiomegaly | class11 | Pleural thickening |
| class4 | Consolidation | class12 | Pneumothorax |
| class5 | ILD | class13 | Pulmonary fibrosis |
| class6 | Infiltration | normal | No finding |
| class7 | Lung opacity | | |

## Demo
![Classification web demo](results/demo.png)

*Gradio web demo (`src/image_classification_app.py`) on an external test X-ray. Not for clinical use.*
*Image: Vivek Pai, [Radiopaedia.org](https://radiopaedia.org/cases/pleural-effusion-7), CC BY-NC-SA 3.0.*
This case has both a pleural effusion and apical fibrotic changes; the model ranks pulmonary fibrosis first and
pleural effusion second, showing the limits of single-label classification.

## Repository structure
```
src/
  convert_to_classification.py    # detection labels -> folder-per-class dataset
  train.py                        # YOLOv8n-cls training
  image_classification_app.py     # Gradio web demo
results/                          # training curves, confusion matrices, metrics CSV
```

## Usage
```bash
pip install -r requirements.txt
python src/convert_to_classification.py    # set DATA_DIR and OUTPUT_DIR first
python src/train.py                        # set the data path first
python src/image_classification_app.py     # needs trained weights at weights/best.pt
```
## Not included in this repository
Dataset images, labels, model weights and prediction images are not included,
because the VinDr-CXR dataset is under a restricted license.

## Acknowledgements
- Dataset: Nguyen et al., "VinDr-CXR," *Scientific Data*, 2022
- Framework: Ultralytics YOLO
- Completed during my internship at Huiying Medical Technology (2026)

## Disclaimer
This is a personal learning project, not a clinical tool. The model has not been validated
for medical use and must not be used for diagnosis.
