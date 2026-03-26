import torch, torchaudio, torchaudio.transforms as T

class PrivacyTransformer:
    def __init__(self, sample_rate=16000):
        self.sr = sample_rate
    def obfuscate(self, waveform, n_steps=4.0):
        return T.PitchShift(self.sr, n_steps=n_steps)(waveform)
