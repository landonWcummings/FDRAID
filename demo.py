import sys
import json
from pathlib import Path
from src.fractal_analysis import get_text_fd
from src.evaluator import load_data, evaluate, THRESHOLD_PATH
from src.visualizer import generate_report

def get_threshold():
    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH, 'r', encoding='utf-8') as f:
            config = json.load(f)
            return config["threshold"], config["human_is_higher"]
    
    print("Threshold file not found. Running full evaluation to determine heuristic...")
    return evaluate()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 demo.py \"Your paragraph here...\"")
        sys.exit(1)
    
    input_text = sys.argv[1]
    fd = get_text_fd(input_text)
    
    try:
        threshold, human_is_higher = get_threshold()
    except Exception as e:
        print(f"Error determining threshold: {e}")
        print(f"Input FD: {fd:.4f}")
        return

    prediction = "Human" if (fd > threshold if human_is_higher else fd < threshold) else "AI"
    
    print("-" * 30)
    print(f"Text: {input_text[:100]}...")
    print(f"Fractal Dimension: {fd:.4f}")
    print(f"Predicted Label: {prediction}")
    print("-" * 30)
    
    # Generate a visual comparison report using samples from the data
    try:
        data = load_data()
        human_sample = next(row['text'] for row in data if row['is_human'])
        ai_sample = next(row['text'] for row in data if not row['is_human'])
        viz_path = generate_report(human_sample, ai_sample)
        print(f"Visualization report generated: {viz_path}")
    except Exception as e:
        print(f"Could not generate visualization: {e}")

if __name__ == "__main__":
    main()
