# Bone Tumor Detection from X-ray Images Using Transfer Learning
## Final-Year College Project Report (Template)

**Project type:** Machine Learning / Deep Learning  
**Classification task:** Normal vs Tumor-labelled bone radiograph  
**Implementation:** Python, PyTorch, ResNet18, Streamlit  
**Student(s):** [Insert names]  
**Department / College:** [Insert details]  
**Guide:** [Insert guide name]  
**Academic year:** [Insert year]

## Abstract
This project implements an educational computer-vision pipeline that classifies bone radiograph images into two dataset-defined classes: normal and tumor-labelled. The system uses transfer learning with a ResNet18 convolutional neural network pretrained on ImageNet, replaces the final classification layer with a two-class output, and fine-tunes the network using labeled images. A Streamlit interface allows a user to upload an image and view the model's class scores. Evaluation includes accuracy, precision, sensitivity/recall, specificity, F1-score, ROC-AUC where defined, and a confusion matrix. The system is intended for academic experimentation only. It is not a medical device and is not validated for diagnosis. In particular, a tumor label can include benign tumors and must not be interpreted as proof of cancer.

## 1. Introduction
Bone tumors can be benign or malignant, and radiographic appearance varies by tumor type, anatomical location, imaging view, and patient factors. Convolutional neural networks can learn visual features from images, but reliable medical use requires representative data, expert-reviewed labels, appropriate patient-level splits, external validation, and clinical evaluation. This project demonstrates a reproducible binary classification workflow rather than a diagnostic product.

## 2. Problem Statement
Develop a Python application that learns to distinguish images labeled `normal` from images labeled `tumor` in a public, appropriately licensed bone-imaging dataset, evaluates the model on a held-out test set, and provides a simple Streamlit demonstration interface.

## 3. Objectives
1. Identify a suitable public bone-imaging dataset and document its labels and usage terms.
2. Prepare train, validation, and test splits.
3. Train a transfer-learning classifier.
4. Evaluate performance using multiple metrics, with emphasis on tumor sensitivity and false negatives.
5. Build a web interface for educational inference.
6. Document ethical, privacy, dataset, and medical-safety limitations.

## 4. Dataset
The recommended dataset is the Bone Tumor X-ray Radiograph Dataset (BTXRD), described in *Scientific Data* (2025) and hosted through Figshare. The published dataset contains 3,746 radiographs: 1,879 normal, 1,525 benign tumor, and 342 malignant tumor images. For this project's binary task, normal images map to `normal`, while benign and malignant tumor images map to `tumor`. This grouping is a computational simplification and does not mean all tumors are cancerous. Check the current dataset license and citation requirements before downloading or redistributing any data.

Dataset source: https://doi.org/10.6084/m9.figshare.27865398  
Dataset paper: https://www.nature.com/articles/s41597-024-04311-y

Record in the final submission:
- Exact dataset version and download date
- License and required citation
- Number of images per class after filtering
- Any excluded images and reasons
- Whether patient/lesion identifiers were available
- Exact split strategy and random seed

## 5. Methodology
### 5.1 Preprocessing
Images are resized to 224 × 224 pixels. Training images receive modest random horizontal flips, small rotations and limited brightness/contrast augmentation. Validation and test images receive resizing only. Pixel values are normalized using ImageNet channel statistics, consistent with the pretrained backbone.

### 5.2 Model
ResNet18 is a convolutional residual network pretrained on ImageNet. Its original final fully connected layer is replaced with a two-output linear layer. The network is fine-tuned using cross-entropy loss and AdamW optimization. The checkpoint with the lowest validation loss is retained.

### 5.3 Data splitting
The supplied utility creates a 70% train, 15% validation, and 15% test split within each class. This is an image-level split for convenience. If multiple images or views belong to one patient or lesion, split by patient/lesion instead; otherwise near-duplicate information can leak into the test set and inflate performance. The test set should be used only for final evaluation.

### 5.4 Web application
The Streamlit interface accepts JPG/PNG-type images, preprocesses them identically to evaluation images, loads the trained checkpoint, and displays the predicted class and raw softmax scores. Scores are not calibrated clinical probabilities.

## 6. Evaluation Metrics
Let TP = tumor images predicted tumor, TN = normal images predicted normal, FP = normal images predicted tumor, and FN = tumor images predicted normal.

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP)
- **Sensitivity / Recall** = TP / (TP + FN)
- **Specificity** = TN / (TN + FP)
- **F1-score** = 2 × Precision × Recall / (Precision + Recall)
- **ROC-AUC** summarizes ranking performance across thresholds when both classes are represented.

Accuracy alone is insufficient, especially when class balance differs. False negatives (tumor-labelled cases predicted normal) deserve particular discussion. Report the confusion matrix, class counts, and all metrics. Include confidence intervals and patient-level/external validation if feasible.

## 7. Results
**Populate this section only after running the code. Do not invent or pre-fill results.**

| Metric | Test result |
|---|---|
| Test image count | [from artifacts/metrics.json] |
| Accuracy | [value] |
| Precision (tumor) | [value] |
| Sensitivity / Recall (tumor) | [value] |
| Specificity (normal) | [value] |
| F1-score (tumor) | [value] |
| ROC-AUC | [value or N/A] |

Insert `artifacts/confusion_matrix.png` and discuss the types of errors observed. Explain whether the test split is patient-level or image-level.

## 8. System Requirements
- Python 3.10 or 3.11
- CPU-capable computer; a compatible GPU can accelerate training
- Packages listed in `requirements.txt`
- Labeled images arranged according to `README.md`

## 9. Limitations and Medical Safety
1. This is a student research prototype, not a medical device or diagnostic service.
2. A `tumor` class may combine benign and malignant tumors. The output cannot determine malignancy or establish cancer.
3. A model can learn dataset-specific artifacts, markers, image borders, or acquisition patterns instead of clinically meaningful features.
4. Data may be imbalanced, mislabeled, or unrepresentative of future patients and hospitals.
5. Image-level splitting can cause leakage when multiple views of one lesion appear in different splits.
6. Performance may vary by anatomy, age, scanner, image quality, institution and demographic group.
7. Softmax scores are not necessarily calibrated probabilities.
8. A negative output must never be used to rule out disease; a positive output must not be treated as a diagnosis.
9. Clinical use would require expert oversight, prospective and external validation, governance, privacy review, and applicable regulatory approval.
10. Do not upload identifiable clinical images to public hosting or demos without explicit authorization and appropriate safeguards.

## 10. Future Scope
- Patient-level split and independent external testing
- Compare ResNet18 against a small CNN and other pretrained architectures
- Calibration and threshold analysis selected on validation data
- Grad-CAM visualization with careful explanation that it is not proof of model reasoning
- Multiclass classification for normal, benign, and malignant labels, only if data quality and sample sizes support it
- Clinician review and bias/error analysis

## 11. Conclusion
The project provides an end-to-end educational workflow for binary classification of bone radiographs, including data preparation, transfer-learning training, quantitative evaluation and a Streamlit interface. Its value is in demonstrating a complete machine-learning lifecycle and critically evaluating model errors. Results must be interpreted in the context of dataset limitations, potential leakage, class definitions and lack of clinical validation. The system must not be used for diagnosis or treatment decisions.

## References
1. Song et al., “A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors,” *Scientific Data*, 2025. https://www.nature.com/articles/s41597-024-04311-y
2. The Cancer Imaging Archive, “Osteosarcoma Tumor Assessment.” https://www.cancerimagingarchive.net/collection/osteosarcoma-tumor-assessment/
3. He et al., “Deep Residual Learning for Image Recognition,” CVPR, 2016. https://doi.org/10.1109/CVPR.2016.90
