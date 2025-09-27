# Human Emotion Detection Using CNN

This project is a comprehensive deep learning solution for detecting human emotions from facial images using **Convolutional Neural Networks (CNN)** trained on the **FER2013 dataset**. The model classifies emotions into seven categories: angry, disgust, fear, happy, neutral, sad, and surprise. This project was created for the **CET313-Artificial Intelligence** course and showcases end-to-end machine learning project execution from data acquisition to deployment.

## 🌐 Live Demo

**Try the model online**: [Emotion Detection Web App](https://edcnn-zno-app.streamlit.app/)

Upload an image and see real-time emotion predictions!

## 📜 Project Overview

This project demonstrates comprehensive expertise in **deep learning and computer vision** through the development of an emotion recognition system. The implementation showcases a complete machine learning pipeline with rigorous evaluation methodology.

### Key Technical Achievements:
* **Custom CNN Architecture**: Engineered from scratch using TensorFlow/Keras with 4.5M parameters
* **Advanced Data Augmentation**: Implemented rotation, shifting, shearing, and flipping techniques for robust generalization
* **Comprehensive Evaluation**: Multi-metric analysis including ROC-AUC, confusion matrices, and calibration curves
* **Cross-Dataset Validation**: Tested on external CK+ dataset demonstrating model robustness
* **Web Deployment**: Successfully deployed using Streamlit for real-world accessibility

### Development Workflow:
* **Data Acquisition & Exploration**: Comprehensive analysis of FER2013 dataset characteristics and class distribution
* **Data Preprocessing & Augmentation**: Strategic augmentation pipeline to mitigate overfitting and improve generalization
* **Model Architecture Design**: Custom CNN with hierarchical feature learning and regularization techniques
* **Training Optimization**: Advanced techniques including early stopping, learning rate scheduling, and transfer learning
* **Rigorous Evaluation**: Multi-faceted assessment using validation, test, and external datasets
* **Model Interpretability**: Class Activation Maps (CAM) for understanding model decision-making

**Final Performance**: 66.43% validation accuracy, 65.99% test accuracy. While functional, the model exhibits limitations in distinguishing between similar emotions (anger/sad, fear/neutral) and shows overconfidence in predictions, highlighting the complexity of emotion recognition and areas for improvement.

## 🎯 Emotion Categories

The model classifies facial expressions into 7 emotion categories:
- Angry
- Disgusted
- Fearful
- Happy
- Neutral
- Sad
- Surprised

## 📊 Dataset

The model is trained on the **FER2013 dataset** which contains:
- **Training**: 22,968 images
- **Validation**: 5,741 images
- **Testing**: 7,178 images
- **Image size**: 48x48 pixels (grayscale)

**Dataset Download**: [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

Additional testing performed on **CK+ dataset** (981 images) for external validation.
Download [here](https://www.kaggle.com/datasets/yashwantyarra/ck-48)

## 🏗️ Model Architecture

The CNN model consists of:
- **5 Convolutional layers** with increasing filter sizes (32, 64, 128, 512, 512)
- **Batch Normalization** after each conv layer
- **MaxPooling** layers for dimensionality reduction
- **Dropout layers** (0.25) for regularization
- **2 Dense layers** (256, 512 neurons) with batch normalization
- **Output layer** with 7 neurons (softmax activation)

**Total Parameters**: 4,496,903 (17.15 MB)

## 📈 Performance Results & Analysis

### Model Performance
- **Validation Accuracy**: 66.43%
- **Test Accuracy**: 65.99%
- **External Dataset (CK+)**: 68.91%
- **Training Time**: ~4.5 hours

### Critical Analysis
The comprehensive evaluation revealed several key insights:
- **Strengths**: Better performance on distinct emotions like 'happy' and 'surprised'
- **Challenges**: Difficulty distinguishing between similar emotions (angry/sad, fear/neutral)
- **Real-world Limitations**: Performance degradation on unseen data and live video feeds
- **Overconfidence**: Calibration curves indicate prediction overconfidence
- **Class Imbalance**: Uneven performance across emotion categories

This analysis demonstrates the complexity of emotion recognition and provides valuable insights for future model improvements.

## 🔧 Key Features

### Data Preprocessing & Augmentation
Strategic augmentation pipeline designed to enhance model robustness:
- **Pixel normalization** (0-1 range) for stable training
- **Rotation** (±5-10 degrees) for angle invariance
- **Width/height shifts** (10%) for position robustness
- **Shear & zoom transformations** for perspective variations
- **Horizontal flipping** for symmetry augmentation
- **Validation split** (20%) for unbiased evaluation

### Model Training Techniques
- **Early Stopping** (patience=10)
- **Learning Rate Reduction** on plateau
- **Transfer Learning** with layer freezing
- **Model Checkpointing**

### Evaluation Methods
- Confusion matrices
- ROC-AUC curves
- Calibration curves
- Class Activation Maps (CAM)
- Confidence score analysis

## 📁 Project Structure

```
Human-Emotion-Detection-Using-CNN/
├── EmotionDetectionProject.ipynb    # Main project notebook
├── HER_Functions.ipynb              # Helper functions
├── Test_img_EDWCNN.ipynb            # Image testing notebook
├── Test_live_video_EDWCNN.ipynb     # Video/webcam testing notebook
├── haarcascades/                    # Face detection cascades
├── report/                          # Project report
├── README.md                        # Project documentation
└── dataset/                         # Download required datasets here
    ├── FER2013/
    │   ├── train/
    │   └── test/
    └── CK+48(structured_FER2013)/
```

**Note**: Model files (`initial_model.keras`, `finedtune_model.keras`) are not included in the repository due to size constraints. Run the `EmotionDetectionProject.ipynb` notebook with the downloaded datasets to generate these models.

## 🚀 Getting Started

To get a local copy up and running, follow these simple steps.

### Prerequisites

You need to have Python installed on your system. The required libraries are:

```bash
pip install tensorflow keras opencv-python matplotlib seaborn numpy pandas scikit-learn
```

### Installation

1. Clone or download this repository

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. Download the FER2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and place it in the appropriate directory as specified in the notebook
2. Make sure the `HER_Functions.ipynb` file is in the same directory as `EmotionDetectionProject.ipynb`
3. Open and run the `EmotionDetectionProject.ipynb` notebook in a Jupyter environment

### Quick Start
```python
# Load the trained model
from tensorflow.keras.models import load_model
model = load_model('initial_model.keras')

# Make predictions
predictions = model.predict(your_image_data)
```

## 📊 Visualization Features

The project includes comprehensive visualization tools:
- Training/validation loss and accuracy curves
- Confusion matrices for all datasets
- ROC-AUC curves for multi-class classification
- Calibration curves for probability assessment
- Class Activation Maps (CAM) for model interpretability
- Sample predictions with confidence scores

## 🔬 Model Analysis

### Class Activation Maps (CAM)
- Visualizes which parts of facial images the model focuses on
- Helps understand model decision-making process
- Generated for both validation and test sets

### Calibration Analysis
- Evaluates prediction confidence reliability
- Plots expected vs actual probabilities
- Performed on validation, test, and external datasets

## ⚡ Training Details

- **Optimizer**: Adam (learning rate: 0.0001)
- **Loss Function**: Categorical Crossentropy
- **Batch Size**: 32
- **Epochs**: 50 (with early stopping)
- **Hardware**: Standard CPU/GPU training

## 🎯 Future Improvements

Based on the current model's limitations, key areas for enhancement include:

- **Architecture Refinement**: Explore transfer learning with proven pre-trained models (VGG, ResNet, EfficientNet)
- **Data Quality**: Acquire cleaner, more diverse datasets with balanced class distribution
- **Advanced Augmentation**: Implement sophisticated techniques to improve generalization
- **Calibration Techniques**: Address prediction overconfidence through calibration methods
- **Multi-modal Approach**: Incorporate additional features beyond facial expressions
- **Real-time Optimization**: Improve performance for live video processing (currently functional locally)
- **Ensemble Methods**: Combine multiple models to improve accuracy and reliability

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements.

## 📝 License

This project is open source and available under the MIT License.

## ✍️ Author

**Zarni Nway Oo** - CET-313 Artificial Intelligence Project

---

*This project demonstrates the application of deep learning techniques for emotion recognition, showcasing data preprocessing, model architecture design, training optimization, and comprehensive evaluation methods.*