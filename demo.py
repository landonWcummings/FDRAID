import sys
import json
from pathlib import Path
import numpy as np
from src.classifier import LogisticModel
from src.evaluator import load_data, evaluate, THRESHOLD_PATH
from src.features import extract_feature_dict, vectorize_feature_dicts
from src.fractal_analysis import get_text_fd
from src.visualizer import generate_report
from src.perplexity_llm import PerplexityClient

def get_detector_config():
    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    print("Threshold file not found. Running evaluation to train detector...")
    return evaluate()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 demo.py \"Your paragraph here...\"")
        sys.exit(1)
    
    input_text = sys.argv[1]
    ppl_client = PerplexityClient()
    
    scores = ppl_client.get_token_scores(input_text)
    nlls = scores["nlls"]
    fd = get_text_fd(input_text, nlls=nlls)
    
    try:
        config = get_detector_config()
    except Exception as e:
        print(f"Error loading detector config: {e}")
        print(f"Input FD: {fd:.4f}")
        return

    if "model" in config:
        model = LogisticModel.from_dict(config["model"])
        features = extract_feature_dict(scores, include_fractal=True)
        x, _ = vectorize_feature_dicts([features], model.feature_names)
        probability_ai = float(model.predict_proba(x)[0])
        threshold = float(config["primary_threshold"])
        prediction = "AI" if probability_ai >= threshold else "Human"
    else:
        # Backward compatibility with prototype threshold files.
        threshold = float(config["threshold"])
        human_is_higher = bool(config["human_is_higher"])
        probability_ai = np.nan
        prediction = "Human" if (fd > threshold if human_is_higher else fd < threshold) else "AI"
    
    print("-" * 30)
    print(f"Text: {input_text[:100]}...")
    print(f"Fractal Dimension: {fd:.4f}")
    if not np.isnan(probability_ai):
        print(f"AI Probability: {probability_ai:.4f}")
        print(f"Threshold: {threshold:.4f}")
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
