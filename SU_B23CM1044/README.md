# Speech Assignment 1 — B23CM1044 (Nikhil Upadhye)

## How to Run

All code is in the Colab notebook. Run blocks sequentially.

### Q1: MFCC, Spectral Leakage, Voiced/Unvoiced, Phonetic Mapping
- Block 3: Manual MFCC engine
- Block 4: Spectral leakage & SNR comparison
- Block 5: Voiced/Unvoiced detection via cepstrum
- Block 6: Wav2Vec2 forced alignment + RMSE

### Q2: Disentangled Speaker Recognition
- Block 7: Model training
- Block 8: EER evaluation + t-SNE

### Q3: Ethical Audit & Privacy
- Block 9: Bias audit
- Block 10: Privacy-preserving transformation demo
- Block 11: Fairness loss training
- Block 12: FAD evaluation

## Dataset
LibriSpeech test-clean split (automatically downloaded via torchaudio).

## Results
All plots saved to respective q1/, q2/results/, q3/results/ folders.
