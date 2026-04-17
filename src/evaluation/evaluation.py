"""
Complete Model Evaluation Runner
Runs all evaluation metrics, visualizations, and benchmarks
"""

import sys
import argparse
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).parent))

from src.evaluation.evaluate import ModelEvaluator
from src.evaluation.benchmark import PerformanceBenchmark
from src.models.malnutrition_model import MalnutritionDetectionModel


def main():
    print("="*80)
    print("COMPLETE MODEL EVALUATION")
    print("="*80)
    print()

    model_path = 'models/checkpoints/best_model.pth'
    data_dir = 'data/processed'
    output_dir = 'results/final_evaluation'

    print("This will evaluate your trained model on the test set.")
    print()
    print(f"Model: {model_path}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print()

    print("Options:")
    print("1. Run complete evaluation (metrics + visualizations + Grad-CAM + benchmark)")
    print("2. Run fast evaluation (skip Grad-CAM and benchmark)")
    print("3. Run metrics only (skip all visualizations)")
    print("4. Exit")
    print()

    choice = input("Enter your choice (1-4): ").strip()
    print()

    if choice == '4':
        print("Exiting...")
        return

    skip_gradcam = choice in ['2', '3']
    skip_benchmark = choice in ['2', '3']
    skip_plots = choice == '3'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print()

    if choice not in ['1', '2', '3']:
        print("Invalid choice. Running complete evaluation...")
        skip_gradcam = False
        skip_benchmark = False
        skip_plots = False

    print("\n" + "="*80)
    print("STEP 1: TEST SET EVALUATION")
    print("="*80)

    evaluator = ModelEvaluator(
        model_path=model_path,
        data_dir=data_dir,
        device=device
    )

    y_true, y_pred, y_probs = evaluator.evaluate()

    if not skip_plots:
        evaluator.generate_report(
            y_true, y_pred, y_probs,
            output_dir=output_dir
        )
    else:
        evaluator.metrics_calculator.print_metrics(
            evaluator.metrics_calculator.calculate_metrics(y_true, y_pred, y_probs)
        )

    if not skip_benchmark:
        print("\n" + "="*80)
        print("STEP 2: PERFORMANCE BENCHMARKING")
        print("="*80)

        try:
            model = MalnutritionDetectionModel(
                num_classes=2,
                pretrained=False,
                use_multimodal=True
            )

            checkpoint = torch.load(model_path, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)

            benchmark = PerformanceBenchmark(model, device=device)
            benchmark.run_all_benchmarks(input_shape=(1, 3, 224, 224))

        except Exception as e:
            print(f"Warning: Benchmarking failed: {e}")

    print("\n" + "="*80)
    print("EVALUATION COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {output_dir}")
    if not skip_plots:
        print("\nGenerated files:")
        print(f"  • {output_dir}/test_metrics.json - All evaluation metrics")
        print(f"  • {output_dir}/plots/ - Confusion matrix, ROC, PR curves")
        if not skip_gradcam:
            print(f"  • {output_dir}/attention_maps/ - Grad-CAM visualizations")
    print("\nNext steps:")
    print("  1. Review metrics in test_metrics.json")
    print("  2. Analyze visualizations in plots/")
    print("  3. Check attention maps to understand model focus")
    print("  4. Compare with baseline/previous results")
    print()
    input("Press Enter to exit...")


if __name__ == "__main__":
    main()
