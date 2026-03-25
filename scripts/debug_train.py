"""Debug script to capture the full error traceback."""
import sys, os, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from scripts.preprocess import get_datasets
    from scripts.model import build_model
    
    train_ds, val_ds, test_ds = get_datasets()
    model, base_model = build_model()
    
    print("[INFO] Attempting a single training step...")
    model.fit(train_ds, validation_data=val_ds, epochs=1)
    print("[SUCCESS] Training works!")
except Exception as e:
    traceback.print_exc()
