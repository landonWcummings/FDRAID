import sys
from src.fractal_analysis import get_text_fd
from src.evaluator import load_data, evaluate
from src.visualizer import generate_report

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 demo.py \"Your paragraph here...\"")
        sys.exit(1)
    
    input_text = sys.argv[1]
    fd = get_text_fd(input_text)
    
    # We need the threshold to make a prediction
    print("Calculating heuristic thresholds from sample data...")
    try:
        threshold, human_is_higher = evaluate()
    except Exception as e:
        print(f"Error loading sample data for thresholding: {e}")
        print(f"Input FD: {fd:.4f}")
        return

    prediction = "Human" if (fd > threshold if human_is_higher else fd < threshold) else "AI"
    
    print("-" * 30)
    print(f"Text: {input_text[:100]}...")
    print(f"Fractal Dimension: {fd:.4f}")
    print(f"Predicted Label: {prediction}")
    print("-" * 30)
    
    # Generate a visual comparison report using samples from the data
    data = load_data()
    human_sample = next(row['text'] for row in data if row['is_human'])
    ai_sample = next(row['text'] for row in data if not row['is_human'])
    
    viz_path = generate_report(human_sample, ai_sample)
    print(f"Visualization report generated: {viz_path}")

if __name__ == "__main__":
    main()
