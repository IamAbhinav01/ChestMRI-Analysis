# Chest CT Scan Classification Project

A deep learning project for classifying chest CT scan images into different lung cancer types and normal cases using PyTorch and ResNet-18.

## 📋 Project Overview

This project implements a convolutional neural network to classify chest CT scan images into four categories:
- **Adenocarcinoma** (left lower lobe, T2N0M0, stage Ib)
- **Large Cell Carcinoma** (left hilum, T2N2M0, stage IIIa)
- **Normal** (healthy lung tissue)
- **Squamous Cell Carcinoma** (left hilum, T1N2M0, stage IIIa)

## 🏗️ Project Structure

```
chestmri/
├── chest.ipynb                    # Main training notebook
├── model_evaluvation.ipynb        # Model evaluation and inference
├── gpu_test.ipynb                 # GPU availability testing
├── chestmri.pth                   # Trained model weights
├── images.jpg                     # Sample image for testing
├── venv/                          # Python virtual environment
└── chestctscan/
    └── Data/
        ├── train/                 # Training dataset (613 images)
        ├── test/                  # Test dataset (290 images)
        └── valid/                 # Validation dataset (72 images)
```

## 🎯 Dataset Information

### Training Data (613 images)
- Adenocarcinoma: 195 images
- Large Cell Carcinoma: 115 images
- Normal: 148 images
- Squamous Cell Carcinoma: 155 images

### Test Data (290 images)
- Adenocarcinoma: 195 images
- Large Cell Carcinoma: 51 images
- Normal: 54 images
- Squamous Cell Carcinoma: 90 images

### Validation Data (72 images)
- Adenocarcinoma: 23 images
- Large Cell Carcinoma: 21 images
- Normal: 13 images
- Squamous Cell Carcinoma: 15 images

## 🛠️ Technical Details

### Model Architecture
- **Base Model**: ResNet-18 (pretrained)
- **Output Layer**: Linear layer with 4 classes
- **Input Size**: 224x224 pixels
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-4)
- **Loss Function**: CrossEntropyLoss
- **Training Epochs**: 29 epochs

### Data Augmentation
- Resize to 224x224
- Random horizontal flip
- Random rotation (±10 degrees)
- Color jitter (brightness and contrast ±0.2)
- Normalization (mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

### Performance
The model achieved approximately **91% accuracy** on the test set after 29 epochs of training.

## 🚀 Getting Started

### Prerequisites
- Python 3.7+
- PyTorch 2.7.1+
- CUDA 11.8+ (for GPU acceleration)
- Required packages:
  ```
  torch
  torchvision
  tqdm
  PIL (Pillow)
  ```

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd chestmri
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install torch torchvision tqdm pillow
   ```

### Usage

#### Training the Model
1. Open `chest.ipynb` in Jupyter Notebook
2. Run all cells to train the model
3. The trained model will be saved as `chestmri.pth`

#### Making Predictions
1. Open `model_evaluvation.ipynb`
2. Load your image and run the inference cells
3. The model will predict the class of the chest CT scan

#### GPU Testing
Run `gpu_test.ipynb` to verify GPU availability for both PyTorch and TensorFlow.

## 📊 Model Performance

The training progress shows:
- **Final Accuracy**: ~91% on test set
- **Training Loss**: Decreased from 0.3242 to ~0.04
- **Validation Accuracy**: Consistent performance around 85-90%

## 🔧 Customization

### Modifying the Model
To use a different architecture, modify the `Chest` class in the notebooks:
```python
class Chest(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.resnet50(pretrained=True)  # Change to ResNet-50
        self.base.fc = nn.Linear(self.base.fc.in_features, 4)
```

### Adding New Classes
1. Add new folders to the data directories
2. Update the number of classes in the model architecture
3. Modify the class list in the evaluation notebook

## 📝 Notes

- The model uses transfer learning with a pretrained ResNet-18 backbone
- Data augmentation is applied to improve generalization
- The project supports both CPU and GPU training
- Model weights are saved in PyTorch format (.pth)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please ensure you have appropriate permissions for medical data usage.

## ⚠️ Disclaimer

This model is for research purposes only and should not be used for actual medical diagnosis without proper validation and approval from medical professionals.

---

**Created with ❤️ for medical imaging research**
