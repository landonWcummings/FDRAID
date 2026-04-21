import json
import numpy as np
from pathlib import Path
from src.fractal_analysis import get_text_fd

DATA_PATH = Path("data/raid_sample.jsonl")
THRESHOLD_PATH = Path("results/threshold.json")

def load_data():
    data = []
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file {DATA_PATH} not found. Please run download_raid_sample.py first.")
    
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def evaluate():
    data = load_data()
    # Shuffle for fair split
    np.random.seed(42)
    np.random.shuffle(data)
    
    split_idx = int(len(data) * 0.8)
    train_set = data[:split_idx]
    test_set = data[split_idx:]
    
    print(f"Evaluating on {len(data)} samples (Train: {len(train_set)}, Test: {len(test_set)})")
    
    # Calculate FD for training set to find threshold
    human_fds = [get_text_fd(row['text']) for row in train_set if row['is_human']]
    ai_fds = [get_text_fd(row['text']) for row in train_set if not row['is_human']]
    
    mean_human = np.mean(human_fds)
    mean_ai = np.mean(ai_fds)
    threshold = (mean_human + mean_ai) / 2
    human_is_higher = mean_human > mean_ai
    
    print(f"Mean Human FD: {mean_human:.4f}")
    print(f"Mean AI FD: {mean_ai:.4f}")
    print(f"Heuristic Threshold: {threshold:.4f}")
    
    # Test on held-out set
    correct = 0
    for row in test_set:
        fd = get_text_fd(row['text'])
        is_human_pred = (fd > threshold) if human_is_higher else (fd < threshold)
        if is_human_pred == row['is_human']:
            correct += 1
            
    accuracy = correct / len(test_set)
    print(f"Test Accuracy: {accuracy:.2%}")
    
    # Save threshold for demo.py to use
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(THRESHOLD_PATH, 'w', encoding='utf-8') as f:
        json.dump(
            {"threshold": float(threshold), "human_is_higher": bool(human_is_higher)},
            f,
        )
    
    return threshold, human_is_higher

if __name__ == "__main__":
    evaluate()
