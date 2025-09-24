import cv2
import numpy as np
import os
import argparse
from pathlib import Path

class FaceDetectionSystem:
    """
    A comprehensive face detection system supporting multiple detection methods:
    1. Haar Cascade Classifiers
    2. DNN-based face detection
    """
    
    def __init__(self):
        # Initialize Haar cascade classifier
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Initialize DNN face detector
        self.dnn_net = None
        self.load_dnn_model()
        
        # Detection parameters
        self.confidence_threshold = 0.5
        
    def load_dnn_model(self):
        """Load DNN face detection model"""
        try:
            # Using OpenCV's DNN face detector (OpenCV 3.3+)
            # Download these files from OpenCV's repository if not available
            model_file = "opencv_face_detector_uint8.pb"
            config_file = "opencv_face_detector.pbtxt"
            
            # Try to load the model files
            if os.path.exists(model_file) and os.path.exists(config_file):
                self.dnn_net = cv2.dnn.readNetFromTensorflow(model_file, config_file)
                print("DNN model loaded successfully")
            else:
                print("DNN model files not found. Using alternative method...")
                # Alternative: Use a simpler approach or download the files
                self.setup_alternative_dnn()
                
        except Exception as e:
            print(f"Error loading DNN model: {e}")
            self.dnn_net = None
    
    def setup_alternative_dnn(self):
        """Setup alternative DNN model if main model files are not available"""
        try:
            # Use the built-in DNN model (if available)
            # This is a simplified approach - in production, you'd download the proper model files
            print("Setting up alternative DNN detection method...")
        except Exception as e:
            print(f"Alternative DNN setup failed: {e}")
    
    def detect_faces_haar(self, image):
        """
        Detect faces using Haar cascade classifier
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of face rectangles [(x, y, w, h), ...]
        """
        # Convert to grayscale for Haar cascade
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces
    
    def detect_faces_dnn(self, image):
        """
        Detect faces using DNN-based detector
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of face rectangles [(x, y, w, h), ...]
        """
        if self.dnn_net is None:
            return []
        
        h, w = image.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), [104, 117, 123])
        
        # Set input to the network
        self.dnn_net.setInput(blob)
        
        # Run forward pass
        detections = self.dnn_net.forward()
        
        faces = []
        
        # Process detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                # Get bounding box coordinates
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                # Convert to (x, y, w, h) format
                faces.append((x1, y1, x2 - x1, y2 - y1))
        
        return faces
    
    def draw_faces(self, image, faces, method_name="", color=(0, 255, 0)):
        """
        Draw bounding boxes around detected faces
        
        Args:
            image: Input image
            faces: List of face rectangles
            method_name: Name of detection method for labeling
            color: Color of bounding boxes (BGR format)
            
        Returns:
            Image with drawn bounding boxes
        """
        result_image = image.copy()
        
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2)
            
            # Add label
            label = f"{method_name} Face"
            cv2.putText(result_image, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result_image
    
    def detect_faces_in_image(self, image_path, method='both', save_result=False):
        """
        Detect faces in a single image
        
        Args:
            image_path: Path to input image
            method: Detection method ('haar', 'dnn', or 'both')
            save_result: Whether to save the result image
        """
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Error: Could not load image {image_path}")
            return
        
        print(f"Processing image: {image_path}")
        print(f"Image shape: {image.shape}")
        
        results = {}
        
        # Haar cascade detection
        if method in ['haar', 'both']:
            faces_haar = self.detect_faces_haar(image)
            results['haar'] = faces_haar
            print(f"Haar cascade detected {len(faces_haar)} faces")
        
        # DNN detection
        if method in ['dnn', 'both'] and self.dnn_net is not None:
            faces_dnn = self.detect_faces_dnn(image)
            results['dnn'] = faces_dnn
            print(f"DNN detected {len(faces_dnn)} faces")
        
        # Create visualization
        if method == 'both' and 'haar' in results and 'dnn' in results:
            # Show both methods side by side
            result_haar = self.draw_faces(image, results['haar'], "Haar", (0, 255, 0))
            result_dnn = self.draw_faces(image, results['dnn'], "DNN", (255, 0, 0))
            
            # Combine images horizontally
            combined = np.hstack([result_haar, result_dnn])
            
            # Add method labels
            cv2.putText(combined, "Haar Cascade", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, "DNN Method", (image.shape[1] + 10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            result_image = combined
        else:
            # Single method
            faces = results.get('haar', results.get('dnn', []))
            color = (0, 255, 0) if 'haar' in results else (255, 0, 0)
            method_name = "Haar" if 'haar' in results else "DNN"
            result_image = self.draw_faces(image, faces, method_name, color)
        
        # Display result
        cv2.imshow('Face Detection Results', result_image)
        
        # Save result if requested
        if save_result:
            output_path = f"face_detection_result_{Path(image_path).stem}.jpg"
            cv2.imwrite(output_path, result_image)
            print(f"Result saved to: {output_path}")
        
        print("Press any key to continue...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return results
    
    def detect_faces_in_video(self, video_source=0, method='haar'):
        """
        Real-time face detection in video
        
        Args:
            video_source: Video source (0 for webcam, or video file path)
            method: Detection method ('haar' or 'dnn')
        """
        # Open video capture
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {video_source}")
            return
        
        print(f"Starting real-time face detection using {method.upper()} method")
        print("Press 'q' to quit, 's' to switch methods, 'c' to capture frame")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame or end of video")
                break
            
            frame_count += 1
            
            # Detect faces based on selected method
            if method == 'haar':
                faces = self.detect_faces_haar(frame)
                color = (0, 255, 0)
                method_name = "Haar"
            elif method == 'dnn' and self.dnn_net is not None:
                faces = self.detect_faces_dnn(frame)
                color = (255, 0, 0)
                method_name = "DNN"
            else:
                faces = self.detect_faces_haar(frame)  # Fallback to Haar
                color = (0, 255, 0)
                method_name = "Haar (Fallback)"
            
            # Draw faces
            result_frame = self.draw_faces(frame, faces, method_name, color)
            
            # Add information overlay
            info_text = f"Method: {method_name} | Faces: {len(faces)} | Frame: {frame_count}"
            cv2.putText(result_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display frame
            cv2.imshow('Real-time Face Detection', result_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Switch detection method
                method = 'dnn' if method == 'haar' else 'haar'
                print(f"Switched to {method.upper()} method")
            elif key == ord('c'):
                # Capture current frame
                filename = f"captured_frame_{frame_count}.jpg"
                cv2.imwrite(filename, result_frame)
                print(f"Frame captured: {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
    
    def batch_process_images(self, input_folder, output_folder=None, method='haar'):
        """
        Process multiple images in a folder
        
        Args:
            input_folder: Path to folder containing images
            output_folder: Path to output folder (optional)
            method: Detection method
        """
        input_path = Path(input_folder)
        if not input_path.exists():
            print(f"Error: Input folder {input_folder} does not exist")
            return
        
        # Create output folder if specified
        if output_folder:
            output_path = Path(output_folder)
            output_path.mkdir(parents=True, exist_ok=True)
        
        # Supported image extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Process all images in folder
        image_files = [f for f in input_path.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        if not image_files:
            print(f"No image files found in {input_folder}")
            return
        
        print(f"Processing {len(image_files)} images...")
        
        total_faces = 0
        for image_file in image_files:
            print(f"\nProcessing: {image_file.name}")
            
            # Load and process image
            image = cv2.imread(str(image_file))
            if image is None:
                print(f"Could not load {image_file.name}")
                continue
            
            # Detect faces
            if method == 'haar':
                faces = self.detect_faces_haar(image)
            elif method == 'dnn' and self.dnn_net is not None:
                faces = self.detect_faces_dnn(image)
            else:
                faces = self.detect_faces_haar(image)
            
            print(f"Detected {len(faces)} faces")
            total_faces += len(faces)
            
            # Draw results and save if output folder specified
            if output_folder:
                result_image = self.draw_faces(image, faces, method.upper())
                output_file = output_path / f"detected_{image_file.name}"
                cv2.imwrite(str(output_file), result_image)
        
        print(f"\nBatch processing complete!")
        print(f"Total faces detected across all images: {total_faces}")


def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='Face Detection System')
    parser.add_argument('--mode', choices=['image', 'video', 'batch'], 
                       default='image', help='Detection mode')
    parser.add_argument('--input', type=str, help='Input image/video file or folder')
    parser.add_argument('--method', choices=['haar', 'dnn', 'both'], 
                       default='haar', help='Detection method')
    parser.add_argument('--output', type=str, help='Output folder for batch processing')
    parser.add_argument('--save', action='store_true', help='Save detection results')
    
    args = parser.parse_args()
    
    # Create face detection system
    detector = FaceDetectionSystem()
    
    if args.mode == 'image':
        if args.input:
            detector.detect_faces_in_image(args.input, args.method, args.save)
        else:
            print("Please provide an input image file using --input")
    
    elif args.mode == 'video':
        video_source = args.input if args.input else 0
        method = args.method if args.method != 'both' else 'haar'
        detector.detect_faces_in_video(video_source, method)
    
    elif args.mode == 'batch':
        if args.input:
            method = args.method if args.method != 'both' else 'haar'
            detector.batch_process_images(args.input, args.output, method)
        else:
            print("Please provide an input folder using --input")


if __name__ == "__main__":
    # Example usage when run directly
    print("Face Detection System")
    print("====================")
    
    detector = FaceDetectionSystem()
    
    # Interactive menu
    while True:
        print("\nSelect an option:")
        print("1. Detect faces in image")
        print("2. Real-time video detection")
        print("3. Batch process images")
        print("4. Exit")
        
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == '1':
            image_path = input("Enter image path: ").strip()
            if image_path:
                method = input("Detection method (haar/dnn/both) [haar]: ").strip() or 'haar'
                detector.detect_faces_in_image(image_path, method, save_result=True)
        
        elif choice == '2':
            source = input("Video source (0 for webcam or file path) [0]: ").strip() or 0
            if source != '0':
                source = source
            else:
                source = 0
            method = input("Detection method (haar/dnn) [haar]: ").strip() or 'haar'
            detector.detect_faces_in_video(source, method)
        
        elif choice == '3':
            folder = input("Enter input folder path: ").strip()
            if folder:
                output = input("Enter output folder path (optional): ").strip() or None
                method = input("Detection method (haar/dnn) [haar]: ").strip() or 'haar'
                detector.batch_process_images(folder, output, method)
        
        elif choice == '4':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please try again.")