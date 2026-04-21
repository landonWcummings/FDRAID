import sys
import json
from pathlib import Path
from src.fractal_analysis import get_text_fd
from src.evaluator import load_data, evaluate, THRESHOLD_PATH
from src.visualizer import generate_report
from src.perplexity_llm import PerplexityClient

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
    ppl_client = PerplexityClient()
    
    # Get NLLs from LLM and then calculate FD
    nlls = ppl_client.get_per_token_nll(input_text)
    fd = get_text_fd(input_text, nlls=nlls)
    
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
        
        # We need NLLs for the samples to visualize them
        h_nlls = ppl_client.get_per_token_nll(human_sample)
        a_nlls = ppl_client.get_per_token_nll(ai_sample)
        
        viz_path = generate_report(human_sample, ai_sample, h_nlls, a_nlls)
        print(f"Visualization report generated: {viz_path}")
    except Exception as e:
        print(f"Could not generate visualization: {e}")

if __name__ == "__main__":
    main()
