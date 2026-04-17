import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
import argparse
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime

from src.models.models import MalnutritionDetectionModel
from src.preprocessing.preprocessing import DataAugmentor

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    print("Warning: OpenCV not available. Webcam mode will not work.")
    print("Install with: pip install opencv-python")
    OPENCV_AVAILABLE = False


class MalnutritionDemo:
    """
    Live demonstration of malnutrition detection
    """

    def __init__(self, model_path: str, device: str = 'cpu'):
        """
        Initialize demo

        Args:
            model_path: Path to trained model checkpoint
            device: Device to run on ('cpu' or 'cuda')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        print(f"Loading model from {model_path}...")
        self.model = MalnutritionDetectionModel(
            num_classes=2,
            pretrained=False,
            use_multimodal=True
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"[OK] Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
            if 'metrics' in checkpoint:
                metrics = checkpoint['metrics']
                print(f"[OK] Model accuracy: {metrics.get('accuracy', 0)*100:.2f}%")
        else:
            self.model.load_state_dict(checkpoint)

        self.model = self.model.to(self.device)
        self.model.eval()
        print("[OK] Model loaded successfully\n")

        self.transform = DataAugmentor(mode='val').transform

        self.class_names = ['Malnutrition', 'Nutrition (Healthy)']
        self.class_colors = ['#FF6B6B', '#51CF66']

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input

        Args:
            image: Input image (RGB numpy array)

        Returns:
            Preprocessed tensor
        """
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        pil_image = Image.fromarray(image)

        transformed = self.transform(image=np.array(pil_image))
        tensor = transformed['image']

        return tensor.unsqueeze(0).to(self.device)

    def predict(self, image: np.ndarray) -> dict:
        """
        Make prediction on image

        Args:
            image: Input image (RGB numpy array)

        Returns:
            Dictionary with prediction results
        """
        input_tensor = self.preprocess_image(image)

        with torch.no_grad():
            outputs = self.model(input_tensor)

        probs = torch.softmax(outputs['severity_logits'], dim=1)
        confidence = torch.max(probs, dim=1)[0].item()
        prediction = torch.argmax(probs, dim=1).item()

        confidence_score = outputs.get('confidence', torch.tensor([confidence]))[0].item()

        return {
            'prediction': prediction,
            'class_name': self.class_names[prediction],
            'confidence': confidence * 100,
            'probabilities': {
                'Malnutrition': probs[0][0].item() * 100,
                'Healthy': probs[0][1].item() * 100
            },
            'confidence_score': confidence_score * 100
        }

    def predict_from_file(self, image_path: str, save_result: bool = True):
        """
        Predict from image file

        Args:
            image_path: Path to image file
            save_result: Whether to save visualization
        """
        print(f"\n{'='*80}")
        print(f"Processing image: {image_path}")
        print(f"{'='*80}")

        try:
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
        except Exception as e:
            print(f"Error loading image: {e}")
            return

        result = self.predict(image_np)

        self._display_results(result)

        if save_result:
            self._visualize_prediction(image_np, result, save_path=f'results/demo_result_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')

    def predict_from_webcam(self, save_frames: bool = False):
        """
        Real-time prediction from webcam

        Args:
            save_frames: Whether to save prediction frames
        """
        if not OPENCV_AVAILABLE:
            print("Error: OpenCV is required for webcam mode")
            print("Install with: pip install opencv-python")
            return

        print(f"\n{'='*80}")
        print("WEBCAM MODE - Real-time Malnutrition Detection")
        print(f"{'='*80}")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        print("Press SPACE to capture and analyze\n")

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_count = 0
        prediction_mode = False
        last_result = None

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to capture frame")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                display_frame = frame.copy()

                cv2.putText(display_frame, "Press SPACE to analyze", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Press 'q' to quit", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                if last_result is not None:
                    self._overlay_prediction(display_frame, last_result)

                cv2.imshow('Malnutrition Detection Demo', display_frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    print("\nQuitting...")
                    break

                elif key == ord(' '):
                    print(f"\n{'='*80}")
                    print(f"Analyzing frame {frame_count}...")
                    print(f"{'='*80}")

                    last_result = self.predict(frame_rgb)

                    self._display_results(last_result)

                    frame_count += 1

                elif key == ord('s') and last_result is not None:
                    save_path = f'results/webcam_capture_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
                    self._visualize_prediction(frame_rgb, last_result, save_path=save_path)
                    print(f"[OK] Frame saved to {save_path}")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n[OK] Webcam closed")

    def _display_results(self, result: dict):
        print(f"\n{'='*80}")
        print("PREDICTION RESULTS")
        print(f"{'='*80}")
        print(f"Prediction:  {result['class_name']}")
        print(f"Confidence:  {result['confidence']:.2f}%")
        print(f"\nProbabilities:")
        print(f"  Malnutrition: {result['probabilities']['Malnutrition']:.2f}%")
        print(f"  Healthy:      {result['probabilities']['Healthy']:.2f}%")

        if result['confidence'] < 70:
            print(f"\n[!] Warning: Low confidence prediction")

        if result['prediction'] == 0:
            print(f"\n[!] ALERT: Malnutrition detected!")
            print(f"    Recommendation: Immediate nutritional assessment required")
        else:
            print(f"\n[OK] Status: Healthy nutritional status")

        print(f"{'='*80}\n")

    def _overlay_prediction(self, frame: np.ndarray, result: dict):
        height, width = frame.shape[:2]

        if result['prediction'] == 0:
            color = (0, 0, 255)
            status = "MALNUTRITION DETECTED"
        else:
            color = (0, 255, 0)
            status = "HEALTHY"

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, status, (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(frame, f"Confidence: {result['confidence']:.1f}%", (10, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Malnutrition: {result['probabilities']['Malnutrition']:.1f}%", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    def _visualize_prediction(self, image: np.ndarray, result: dict, save_path: str):
        """
        Create and save visualization of prediction

        Args:
            image: Original image
            result: Prediction results
            save_path: Path to save visualization
        """
        fig, ax = plt.subplots(1, 2, figsize=(14, 6))

        ax[0].imshow(image)
        ax[0].axis('off')
        ax[0].set_title('Input Image', fontsize=14, fontweight='bold')

        prediction_text = f"{result['class_name']}\nConfidence: {result['confidence']:.2f}%"

        color = self.class_colors[result['prediction']]

        ax[1].text(0.5, 0.6, result['class_name'], 
                  ha='center', va='center', fontsize=32, fontweight='bold', color=color)
        ax[1].text(0.5, 0.4, f"Confidence: {result['confidence']:.1f}%",
                  ha='center', va='center', fontsize=20)

        probs = [result['probabilities']['Malnutrition'], result['probabilities']['Healthy']]
        bar_y = [0.25, 0.15]
        colors = ['#FF6B6B', '#51CF66']

        for i, (prob, y, c) in enumerate(zip(probs, bar_y, colors)):
            ax[1].barh(y, prob/100, height=0.05, color=c, alpha=0.7)
            ax[1].text(0.5, y, f"{self.class_names[i]}: {prob:.1f}%",
                      ha='center', va='center', fontsize=12, fontweight='bold')

        ax[1].set_xlim([0, 1])
        ax[1].set_ylim([0, 1])
        ax[1].axis('off')
        ax[1].set_title('Prediction', fontsize=14, fontweight='bold')

        if result['prediction'] == 0:
            recommendation = "[!] ALERT: Immediate nutritional assessment required"
            rec_color = '#FF6B6B'
        else:
            recommendation = "[OK] Healthy nutritional status"
            rec_color = '#51CF66'

        fig.text(0.5, 0.05, recommendation, ha='center', fontsize=14, 
                fontweight='bold', color=rec_color)

        plt.tight_layout()

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n[OK] Visualization saved to: {save_path}")
        plt.close()


def main():
    print("="*80)
    print("MALNUTRITION DETECTION - LIVE DEMO")
    print("="*80)
    print()
    
    # Default settings
    model_path = 'models/checkpoints/best_model.pth'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first!")
        print()
        input("Press Enter to exit...")
        return
    
    # User-friendly menu (sample-sample options removed)
    print("Select Demo Mode:")
    print("1. Test with custom image (enter path)")
    print("2. Real-time webcam detection")
    print("3. Exit")
    print()
    
    choice = input("Enter your choice (1-3): ").strip()
    print()
    
    # Initialize demo
    demo = MalnutritionDemo(model_path, device=device)
    
    if choice == '1':
        # Custom image path
        img_path = input("Enter path to image file: ").strip().strip('"').strip("'")
        
        if Path(img_path).exists():
            demo.predict_from_file(img_path)
        else:
            print(f"Error: Image not found at: {img_path}")
    
    elif choice == '2':
        # Webcam mode
        if not OPENCV_AVAILABLE:
            print("Error: OpenCV is required for webcam mode")
            print("Install with: pip install opencv-python")
        else:
            print("Starting webcam mode...")
            print("Controls: SPACE=analyze, S=save, Q=quit")
            print()
            input("Press Enter to start...")
            demo.predict_from_webcam(save_frames=True)
    
    elif choice == '3':
        print("Exiting...")
        return
    
    else:
        print("Invalid choice. Please run the script again and select 1-3.")
    
    print()
    print("="*80)
    print("Demo complete! Results saved to: results/")
    print("="*80)
    print()
    input("Press Enter to exit...")


if __name__ == "__main__":
    main()
