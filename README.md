# wheat-harvesting
identifies the vehicles on the video from drone to make sure the harvesting process is optimal
# 🌾 AgroEye: Smart Harvest & Agri-Logistics Optimizer

An AI-powered computer vision system designed for real-time monitoring of wheat harvesting operations and machinery logistics using drone video streams. 

Built with **Python 3.12**, **Streamlit**, and **Roboflow Inference SDK (YOLO)**.

---

## 📊 Business Case Study & Problem Statement
In large-scale agricultural harvesting, a single minute of combine harvester downtime due to grain truck delays costs agro-holding operations thousands of dollars. Conversely, having too many trucks idling in the field leads to excessive fuel waste.

**AgroEye** solves this logistics bottleneck by:
1. Automatically identifying and counting different machinery classes from aerial video streams.
2. Tracking active harvesters (`Combines`), support vehicles (`Trucks`), and field-clearing units (`Tractors`).
3. Providing real-time machinery distribution metrics to optimize logistics and prevent combine downtime.

---

## 🛠️ Tech Stack
* **Programming Language:** Python 3.12
* **Web UI Framework:** Streamlit
* **Computer Vision Kernel:** Roboflow Inference SDK (YOLO architecture)
* **Image/Video Processing:** OpenCV (Dynamic matrix rendering)

---

## 📉 Model Performance & Analytics
* **Current Model Precision:** `69% mAP@0.5`
* **Performance Analysis:** The model shows high confidence (~90%) when capturing distinct, high-contrast objects like `Combines` due to their unique shapes and signature colors. The overall mAP sits at 69% primarily due to the complex visual nature of smaller `Tractors` which occasionally blend into the crop field pattern or dust clouds (currently undergoing dataset optimization).

### Current Deployment Interface:
The system features an interactive UI equipped with:
* **Confidence Threshold Slider:** Allows operators to lower the filter down to 10-15% to lock on low-confidence tracking units (e.g., dusty or distant tractors) without losing target tracking.
* **Frame Skip Optimizer:** Adjusts core processing speed to seamlessly maintain high-FPS video streaming completely on local edge devices.

---

## 🔧 Future Road Map (Next Steps for Production)
To push the current 69% mAP closer to a 90%+ production standard, the next development cycles will focus on:
1. **Motion Blur Augmentation:** Adding synthetic velocity distortion to the dataset to adapt the network to high-speed drone camera shifts.
2. **Background Negative Frames:** Injecting unlabelled footage of empty crop fields to suppress false-positive detections.
3. **Class Balancing:** Expanding the training set with rare support vehicle angles to boost the tractor class confidence score.

---

## 🚀 How to Run Locally

1. Clone the repository:
```bash
git clone https://github.com
cd agroeye-optimizer
```

2. Install the necessary dependencies (Python 3.12 verified):
```bash
py -3.12 -m pip install streamlit inference opencv-contrib-python pillow numpy
```

3. Configure your credentials inside `app.py`:
```python
model_id = "your-agro-project-id/version"
api_key = "YOUR_ROBOFLOW_PRIVATE_API_KEY"
```

4. Launch the Streamlit server:
```bash
py -3.12 -m streamlit run app.py
```
