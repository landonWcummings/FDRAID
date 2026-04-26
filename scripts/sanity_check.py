import json
from pathlib import Path
from src.perplexity_llm import PerplexityClient
from src.features import extract_feature_dict

def test_perplexity_client():
    print("Testing PerplexityClient...")
    client = PerplexityClient()
    test_text = "The quick brown fox jumps over the lazy dog."
    
    try:
        scores = client.get_token_scores(test_text)
        nlls = scores["nlls"]
        
        # Assert NLL list is non-empty
        assert len(nlls) > 0, "NLL list should not be empty"
        
        # Assert all elements are numeric and not dummy constants (e.g., all zeros)
        assert all(isinstance(x, (int, float)) for x in nlls), "All NLLs must be numeric"
        
        # Check that they aren't just a constant vector of 0s or similar
        if len(nlls) > 1:
            assert len(set(nlls)) > 1, "NLLs should not be a constant vector (indicates dummy data)"

        features = extract_feature_dict(scores)
        assert "perplexity" in features, "Missing baseline perplexity feature"
        assert "fd_higuchi_nll" in features, "Missing fractal feature"
            
        print("PerplexityClient sanity check passed.")
    except Exception as e:
        print(f"PerplexityClient sanity check failed: {e}")
        return False
    return True

def test_threshold_json():
    print("Testing results/threshold.json...")
    path = Path("results/threshold.json")
    if not path.exists():
        print(f"❌ threshold.json not found at {path}")
        return False
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if "model" in data:
            assert "primary_threshold" in data, "Missing 'primary_threshold' key"
            assert "target_fpr_thresholds" in data, "Missing FPR thresholds"
            assert isinstance(data["primary_threshold"], (int, float)), "'primary_threshold' must be numeric"
            assert "feature_names" in data["model"], "Missing model feature names"
        else:
            # Backward compatibility with the earlier prototype format.
            assert "threshold" in data, "Missing 'threshold' key"
            assert "human_is_higher" in data, "Missing 'human_is_higher' key"
            assert isinstance(data["threshold"], (int, float)), "'threshold' must be a number"
            assert isinstance(data["human_is_higher"], bool), "'human_is_higher' must be a boolean"
            
        print("threshold.json sanity check passed.")
    except Exception as e:
        print(f"threshold.json sanity check failed: {e}")
        return False
    return True

def main():
    success = True
    if not test_perplexity_client():
        success = False
    if not test_threshold_json():
        success = False
        
    if success:
        print("\nALL SANITY CHECKS PASSED")
        exit(0)
    else:
        print("\nSOME SANITY CHECKS FAILED")
        exit(1)

if __name__ == "__main__":
    main()
