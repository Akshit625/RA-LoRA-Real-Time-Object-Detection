# RA-LoRA: Resource-Aware Parameter-Efficient Fine-Tuning for Real-Time Object Detection on Edge Devices

## Project Overview

RA-LoRA is an AI-based real-time object detection project that explores Parameter-Efficient Fine-Tuning (PEFT) techniques to improve model adaptation while considering the limited computational resources of edge devices.

The project uses a YOLO-based object detection model and a webcam-based interface to perform real-time object detection. It also monitors system resources and evaluates model performance using different fine-tuning approaches.

The primary objective is to investigate the relationship between computational resource consumption and object detection performance, including inference speed, latency, memory utilization, and detection quality.

## Objectives

- Implement real-time object detection using a pre-trained YOLO model.
- Explore Parameter-Efficient Fine-Tuning techniques.
- Compare different fine-tuning approaches.
- Monitor CPU and RAM utilization during model execution.
- Evaluate inference speed, latency, and memory consumption.
- Investigate resource-aware adaptation of LoRA rank for edge-device environments.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Object Detection | YOLOv8 |
| Computer Vision | OpenCV |
| Web Interface | Streamlit |
| Real-Time Communication | WebRTC |
| Parameter-Efficient Fine-Tuning | LoRA, QLoRA, AdaLoRA, DoRA |
| System Monitoring | psutil |
| Data Processing | NumPy |
| Dataset Configuration | YAML |
| Version Control | Git and GitHub |

## PEFT Techniques

The project explores the following fine-tuning approaches:

1. **Full Fine-Tuning:** Updates all trainable model parameters during training.
2. **LoRA (Low-Rank Adaptation):** Introduces small trainable low-rank matrices while keeping the original model weights frozen.
3. **QLoRA:** Combines quantized model weights with LoRA to reduce memory requirements.
4. **AdaLoRA:** Dynamically allocates parameter ranks according to their importance.
5. **DoRA:** Improves weight adaptation by separating weight magnitude and direction.

These approaches provide different trade-offs between computational efficiency, memory usage, and model performance.

## System Architecture and Working

The project follows a modular pipeline:

1. **Model Initialization:** Loads the pre-trained YOLOv8 model using PyTorch.
2. **PEFT Configuration:** Configures the selected fine-tuning approach and its associated parameters.
3. **Webcam Input:** Captures live video frames using OpenCV and WebRTC.
4. **Object Detection:** Processes incoming frames through the YOLO model to identify and detect objects.
5. **Resource Monitoring:** Tracks CPU and RAM utilization during execution.
6. **Performance Evaluation:** Measures inference latency, FPS, and memory consumption.
7. **Visualization:** Displays the live detection output and system performance information through a Streamlit dashboard.

### Working Pipeline

```text
       Webcam Input
            |
            v
      Video Capture
            |
            v
     Pre-processing
            |
            v
    YOLOv8 Detection Model
            |
            v
    Object Detection Results
            |
            v
      Streamlit Dashboard
            |
      +-----+------+
      |            |
      v            v
  Detection     Performance
  Display       Monitoring
                   |
             CPU / RAM / FPS
             / Latency
```

## Performance Metrics

The project evaluates the following metrics:

| Metric | Description |
|---|---|
| FPS | Number of frames processed per second. |
| Inference Latency | Time required to process an input frame. |
| CPU Utilization | Percentage of CPU resources being used. |
| RAM Utilization | Amount of system memory being consumed. |
| Model Memory | Memory requirements of the model. |
| Precision | Proportion of predicted positive detections that are correct. |
| Recall | Proportion of actual objects correctly detected. |
| mAP | Mean Average Precision, used to evaluate object detection quality. |

**Note:** Live webcam frames do not contain ground-truth annotations. Therefore, live mAP and accuracy cannot be calculated directly from webcam predictions. Detection quality should be evaluated using an appropriately labelled validation dataset.

## Project Structure

```text
RA-LoRA-Real-Time-Object-Detection/
│
├── app.py
├── README.md
├── requirements.txt
├── yolov8n.pt
│
├── datasets/
│   └── data.yaml
│
└── src/
    ├── __init__.py
    ├── detector.py
    ├── metrics.py
    ├── peft_adapters.py
    ├── ui.py
    └── webrtc.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Akshit625/RA-LoRA-Real-Time-Object-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd RA-LoRA-Real-Time-Object-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## Hardware and Software Requirements

**Software:**
- Python 3.x
- Windows / Linux
- PyTorch
- Streamlit
- OpenCV

**Hardware:**
- Laptop or desktop computer
- Webcam
- Minimum 8 GB RAM recommended
- NVIDIA GPU optional; CPU-based execution may also be used.

## Project Status

This project is under active research and development.

The current prototype focuses on real-time object detection, PEFT configuration, resource monitoring, and performance evaluation.

The Resource-Aware Adaptive LoRA (RA-LoRA) strategy is an experimental research direction. Its adaptive decision mechanism and resource-performance trade-offs are subject to further implementation and evaluation.

## Future Scope

- Develop and evaluate an adaptive LoRA rank selection mechanism.
- Improve resource-aware model optimization.
- Evaluate performance across different hardware configurations.
- Improve inference efficiency and reduce computational overhead.
- Conduct extensive experiments using labelled datasets.

## Contributors

- Akshit Kothiyal
- Jatin Petwal
- Ayush Bhatt
- Preeti Chaudhary

## Repository

GitHub: https://github.com/Akshit625/RA-LoRA-Real-Time-Object-Detection

---

