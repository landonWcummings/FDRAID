# 1. Ensure data is present
python3 download_raid_sample.py

# 2. Run full evaluation to generate real metrics and threshold
python3 -m src.evaluator

# 3. Verify everything with the sanity check
python3 scripts/sanity_check.py
