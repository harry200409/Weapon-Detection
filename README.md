# Weapon Detection System

A real-time weapon detection system using **YOLOv5** and **YOLOv8** for identifying **guns** and **knives** in images and video streams.

---

## Features
-  Real-time detection of guns and knives  
-  Dual detection system using YOLOv5 and YOLOv8 models  
-  Separate modules for gun and knife detection  
-  Custom-trained models for improved accuracy  
-  Dataset version control using DVC  

---

##  Project Structure

```text
├── gun/                  # Gun detection module
│   ├── dataset/          # Gun detection dataset
│   ├── yolov5/           # YOLOv5 implementation
│   └── app.py            # Gun detection application
├── knife/                # Knife detection module
├── data/                 # Model weights and data
├── gun_detection.py      # Gun detection script
├── knife_detection.py    # Knife detection script
└── requirements.txt      # Project dependencies
```
---

##  Prerequisites
- Python **3.8 or higher**
- CUDA-compatible GPU (recommended)
- Git LFS and DVC for dataset management

---

## ⚙️ Installation

###  1. Clone the repository
```bash
git clone https://github.com/yourusername/Weapon_Detection.git
cd Weapon_Detection
```
### 2. Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate    # On Windows
# OR
source .venv/bin/activate # On Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Pull the model weights and datasets using DVC
```bash
dvc pull
```

### 5. Usage

- Gun Detection
```bash
python gun_detection.py
```

- Knife Detection
```bash
python knife_detection.py
```

### Dataset

The project uses custom datasets for both gun and knife detection:
- Gun dataset: Located in gun/dataset/
- Knife dataset: Located in knife/dataset/

Datasets are managed using DVC for version control and easy sharing.

### Models

- **YOLOv5s**: Pre-trained model for initial detection
- **YOLOv5su**: Custom-trained model for weapon detection
- **YOLOv8n**: Nano version of YOLOv8 for efficient detection

### Contributing

1. Fork the repository
2. Create your feature branch
```bash
git checkout -b feature/AmazingFeature
```
3. Commit your changes
```bash
git commit -m 'Add some AmazingFeature'
``` 
4. Push to the branch
```bash
git push origin feature/AmazingFeature
```
5. Open a Pull Request
