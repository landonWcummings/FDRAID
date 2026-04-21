import json
import numpy as np
from pathlib import Path
from src.fractal_analysis import get_text_fd, nll_to_weighted_walk
from src.perplexity_llm import PerplexityClient

DATA_PATH = Path("data/raid_sample.jsonl")
THRESHOLD_PATH = Path("results/threshold.json")
METRICS_PATH = Path("results/metrics_run.txt")

def load_data():
    data = []
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file {DATA_PATH} not found. Please run download_raid_sample.py first.")
    
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def evaluate():
    # Initialize LLM Client for PPL
    ppl_client = PerplexityClient()
    print(f"Evaluating using model: {ppl_client.model}")
    
    data = load_data()
    # Shuffle for fair split
    seed = 42
    np.random.seed(seed)
    np.random.shuffle(data)
    
    # Use a subset for evaluation if the dataset is large, to avoid API bottlenecks
    subset_size = 200 
    humans = [row for row in data if row['is_human']]
    ais = [row for row in data if not row['is_human']]
    
    if len(humans) < subset_size or len(ais) < subset_size:
        print(f"Warning: Dataset smaller than subset size. Using available samples.")
        sampled_data = humans + ais
    else:
        sampled_data = humans[:subset_size] + ais[:subset_size]
        
    np.random.shuffle(sampled_data)
    
    split_idx = int(len(sampled_data) * 0.8)
    train_set = sampled_data[:split_idx]
    test_set = sampled_data[split_idx:]
    
    print(f"Evaluating on {len(sampled_data)} samples (Train: {len(train_set)}, Test: {len(test_set)})")
    
    def calculate_ppl_fd(text):
        nlls = ppl_client.get_per_token_nll(text)
        return get_text_fd(text, nlls=nlls)

    # Calculate FD for training set to find threshold
    human_fds = []
    ai_fds = []
    
    for row in train_set:
        try:
            fd = calculate_ppl_fd(row['text'])
            if row['is_human']:
                human_fds.append(fd)
            else:
                ai_fds.append(fd)
        except Exception as e:
            print(f"Skipping sample due to error: {e}")

    if not human_fds or not ai_fds:
        raise RuntimeError("Insufficient data collected for both classes to determine threshold.")
    
    mean_human = np.mean(human_fds)
    mean_ai = np.mean(ai_fds)
    threshold = (mean_human + mean_ai) / 2
    human_is_higher = mean_human > mean_ai
    
    print(f"Mean Human FD: {mean_human:.4f}")
    print(f"Mean AI FD: {mean_ai:.4f}")
    print(f"Heuristic Threshold: {threshold:.4f}")
    
    # Test on held-out set
    correct = 0
    test_count = 0
    for row in test_set:
        try:
            fd = calculate_ppl_fd(row['text'])
            is_human_pred = (fd > threshold) if human_is_higher else (fd < threshold)
            if is_human_pred == row['is_human']:
                correct += 1
            test_count += 1
        except Exception as e:
            print(f"Skipping test sample due to error: {e}")
            
    accuracy = correct / test_count if test_count > 0 else 0
    print(f"Test Accuracy: {accuracy:.2%}")
    
    # Save threshold for demo.py to use
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(THRESHOLD_PATH, 'w', encoding='utf-8') as f:
        json.dump(
            {
                "threshold": float(threshold), 
                "human_is_higher": bool(human_is_higher)
            },
            f,
        )

    # Capture verbatim metrics to results/metrics_run.txt
    with open(METRICS_PATH, 'w', encoding='utf-8') as f:
        f.write("--- Evaluation Metrics ---\n")
        f.write(f"Seed: {seed}\n")
        f.write(f"Model: {ppl_client.model}\n")
        f.write(f"Train size: {len(train_set)}\n")
        f.write(f"Test size: {len(test_set)}\n")
        f.write(f"Mean Human FD: {float(mean_human):.4f}\n")
        f.write(f"Mean AI FD: {float(mean_ai):.4f}\n")
        f.write(f"Threshold: {float(threshold):.4f}\n")
        f.write(f"Human is Higher: {bool(human_is_higher)}\n")
        f.write(f"Test Accuracy: {float(accuracy):.2%}\n")
    
    return threshold, human_is_higher

if __name__ == "__main__":
    evaluate()
