import numpy as np
from scipy.fftpack import dct
import torchaudio, matplotlib.pyplot as plt, os

def manual_mfcc(y, sr, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40, pre_emph=0.97):
    y_pre = np.append(y[0], y[1:] - pre_emph * y[:-1])
    frame_len = n_fft
    num_frames = 1 + (len(y_pre) - frame_len) // hop_length
    frames = np.stack([y_pre[i*hop_length:i*hop_length+frame_len] for i in range(num_frames)])
    frames *= np.hamming(frame_len)
    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    pow_frames = (1.0/n_fft)*(mag**2)
    low_freq_mel, high_freq_mel = 0, 2595*np.log10(1+(sr/2)/700)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, n_mels+2)
    hz_points = 700*(10**(mel_points/2595)-1)
    bin_pts = np.floor((n_fft+1)*hz_points/sr).astype(int)
    fbank = np.zeros((n_mels, n_fft//2+1))
    for m in range(1, n_mels+1):
        for k in range(bin_pts[m-1], bin_pts[m]):
            if bin_pts[m]!=bin_pts[m-1]: fbank[m-1,k]=(k-bin_pts[m-1])/(bin_pts[m]-bin_pts[m-1])
        for k in range(bin_pts[m], bin_pts[m+1]):
            if bin_pts[m+1]!=bin_pts[m]: fbank[m-1,k]=(bin_pts[m+1]-k)/(bin_pts[m+1]-bin_pts[m])
    fb = np.dot(pow_frames, fbank.T)
    fb = np.where(fb==0, np.finfo(float).eps, fb)
    fb = 20*np.log10(fb)
    mfccs = dct(fb, type=2, axis=1, norm="ortho")[:,:n_mfcc]
    return mfccs, fb
