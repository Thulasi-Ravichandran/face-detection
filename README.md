# Face Detection System

A comprehensive face detection system using OpenCV with both Haar Cascade and DNN-based detection methods.

## Features

- **Multiple Detection Methods**:
  - Haar Cascade Classifiers (fast, traditional)
  - DNN-based detection (accurate, modern)
  - Side-by-side comparison mode

- **Flexible Input Options**:
  - Single image processing
  - Real-time video/webcam detection
  - Batch processing of image folders

- **Interactive Features**:
  - Real-time method switching
  - Frame capture capability
  - Results saving and visualization

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd face-detection
```

2. Create virtual environment (recommended):
```bash
python -m venv face_detection_env
source face_detection_env/bin/activate  # Linux/Mac
# OR
face_detection_env\Scripts\activate     # Windows
```

3. Install dependencies:
```bash
pip install opencv-python numpy
```

## Quick Start

### Interactive Mode
```bash
python face_detection.py
```
Follow the menu prompts to select detection mode.

### Command Line Usage

**Single Image Detection:**
```bash
python face_detection.py --mode image --input photo.jpg --method both --save
```

**Real-time Webcam:**
```bash
python face_detection.py --mode video --method haar
```

**Batch Processing:**
```bash
python face_detection.py --mode batch --input ./test_images --output ./results --method dnn
```

## Setup Test Images

Run the setup script to download sample images:
```bash
python setup_test_images.py
```

## Project Structure

```
face-detection/
├── face_detection.py          # Main face detection system
├── setup_test_images.py       # Script to download test images
├── test_images/               # Input images for testing
├── results/                   # Output folder for processed images
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
└── .gitignore                # Git ignore rules
```

## Usage Examples

### 1. Image Processing
- Load an image and detect faces
- Compare Haar vs DNN methods
- Save results with bounding boxes

### 2. Real-time Video
- Use webcam for live face detection
- Switch between detection methods (press 's')
- Capture frames (press 'c')
- Quit (press 'q')

### 3. Batch Processing
- Process entire folders of images
- Automatically save results
- Generate detection statistics

## Detection Methods

### Haar Cascade
- **Pros**: Fast, lightweight, no additional model files needed
- **Cons**: Less accurate, sensitive to face orientation
- **Best for**: Real-time applications, resource-constrained environments

### DNN-based
- **Pros**: More accurate, better with various angles and lighting
- **Cons**: Slower, requires model files
- **Best for**: High-accuracy requirements, offline processing

## Configuration

### Detection Parameters
- Confidence threshold: Adjustable in `confidence_threshold` parameter
- Scale factor: Modify `scaleFactor` in Haar detection
- Minimum face size: Set `minSize` parameter

### Output Options
- Bounding box colors: Customize in `draw_faces()` method
- Save formats: Modify file extensions in save functions
- Display resolution: Adjust window sizes

## Troubleshooting

### Common Issues

**Import Error: No module named 'cv2'**
```bash
pip install opencv-python
```

**Camera Permission Issues**
- Ensure VS Code/Python has camera permissions
- Try running as administrator (Windows)

**DNN Model Not Found**
- The system falls back to Haar cascades automatically
- Download OpenCV DNN models for full functionality:
  - `opencv_face_detector_uint8.pb`
  - `opencv_face_detector.pbtxt`

**No Images Found**
- Run `python setup_test_images.py` to download sample images
- Ensure image files are in supported formats (jpg, png, bmp, tiff)

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- OpenCV community for the computer vision library
- Haar cascade classifiers from OpenCV
- DNN face detection models from OpenCV's repository