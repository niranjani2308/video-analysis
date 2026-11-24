# Testing and Verification Strategy

## Test Coverage
The system includes comprehensive automated testing via `pytest`:
1. `tests/test_ingestion.py`:
   - Valid video stream verification
   - Non-existent file detection (`FileNotFoundError`)
   - 0-byte corrupt file rejection (`CorruptVideoError`)
   - Unsupported file format validation (`InvalidExtensionError`)
   - File size ceiling enforcement (`FileTooLargeError`)
2. `tests/test_preprocessing.py`:
   - Frame sampling step and rate correctness
   - Resolution resizing to 128x128 RGB
   - Float32 normalization in [0, 1]
   - Timestamp monotonicity
3. `tests/test_datasets.py`:
   - VideoSplitter disjointness across train, val, and test splits (zero video or frame overlap)
   - PyTorch Dataset and DataLoader integration
4. `tests/test_models.py`:
   - ConvAutoencoder forward pass dimensions and loss computation
   - Checkpoint serialization and deserialization roundtrip
   - Statistical baseline computation
5. `tests/test_inference.py`:
   - Frame-level anomaly scorer output stability
   - Temporal event grouping and gap merging
   - Metric calculation (ROC-AUC, PR-AUC, Precision, Recall, F1)
6. `tests/test_api.py`:
   - Health check endpoint
   - Upload and status tracking lifecycle
   - Human review PATCH state transition

## Running the Tests
```cmd
python -m pytest -q
```
