"""
================================================================================
Module Name  : features.py
Course       : BITS Pilani WILP — Speech Processing (Assignment 1)
Group        : Group 10 (Sheetal Prakash Baranwal, Prashant Sharma, Nishant Choudhary)
Purpose      : Digital Signal Processing (DSP) and Acoustic Feature Extraction
               Pipeline for Spoken Command Recognition (HMM-GMM).

Description  :
    Implements all preprocessing and acoustic feature extraction steps required
    for Task 1 (audio normalization & trimming) and Task 2 (Items 5–8) of the
    assignment, shared consistently between offline training (`train_and_evaluate.py`)
    and real-time web inference (`app.py`):
      1. Audio Loading & Silence Trimming (`load_and_trim_audio`):
         - Reads WAV files, downmixes stereo to mono, resamples to 16 kHz,
           peak-normalizes amplitude to [-1, 1], and trims leading/trailing
           silence (top_db=25 dB) while preserving unvoiced fricatives (/s/, /f/).
      2. Pre-Emphasis Filtering (`pre_emphasis` — Task 2, Item 5):
         - Applies first-order high-pass filter y[n] = x[n] - 0.97 * x[n-1]
           to compensate for glottal roll-off and amplify consonant energy.
      3. Framing & Hamming Windowing (`framing_and_windowing` — Task 2, Item 5):
         - Segments emphasized speech into overlapping 25 ms frames (400 samples)
           with a 10 ms hop stride (160 samples) and applies a Hamming window to
           suppress spectral leakage at frame boundaries.
      4. FFT & Mel-Scale Filterbank (`compute_fft_and_mel` — Task 2, Item 6):
         - Computes a 512-point real FFT power spectrum per frame and projects it
           onto 26 triangular Mel-spaced filterbanks (0–8000 Hz) with log energy
           compression.
      5. MFCC & Dynamic Derivative Extraction (`extract_mfcc_features` — Task 2, Items 7–8):
         - Applies Type-II Discrete Cosine Transform (DCT) to extract 13 static
           MFCCs (c0–c12), appends 13 first-order Delta (Δ) and 13 second-order
           Double-Delta (ΔΔ) trajectory coefficients (39-D total), and performs
           utterance-level Cepstral Mean Normalization (CMN).

Dependencies :
    - numpy, soundfile, scipy.fftpack.dct, librosa
================================================================================
"""

import numpy as np
import soundfile as sf
from scipy.fftpack import dct
import librosa


def load_and_trim_audio(file_path, target_sr=16000):
    """
    Loads an audio file as 16 kHz mono float32, peak-normalizes amplitude to [-1, 1],
    and trims leading/trailing silence without clipping weak unvoiced fricatives.

    Args:
        file_path (str): Path to the input .wav recording.
        target_sr (int): Target sampling rate in Hz (default: 16000 Hz).

    Returns:
        tuple: (trimmed_signal (1-D np.ndarray), sampling_rate (int))
    """
    # Read raw waveform samples and native sampling rate
    signal, sr = sf.read(file_path, dtype="float32")

    # Convert multi-channel (stereo) audio to single-channel mono by averaging
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    # Resample audio to uniform 16 kHz if recorded at a different sampling rate
    if sr != target_sr:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Peak-normalize waveform amplitude into [-1.0, 1.0] to handle microphone gain differences
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val

    # Trim leading/trailing silence (25 dB threshold preserves unvoiced onset consonants like /s/ in 'stop')
    trimmed, _ = librosa.effects.trim(signal, top_db=25)

    # Safety fallback: retain original signal if aggressive trimming leaves < 150 ms of speech
    if len(trimmed) < int(0.15 * sr):
        trimmed = signal

    return trimmed, sr


def pre_emphasis(signal, coeff=0.97):
    """
    Task 2 (Item 5a): Applies a first-order pre-emphasis filter to boost high-frequency
    spectral energy attenuated by the glottal source: y[n] = x[n] - alpha * x[n-1].

    Args:
        signal (np.ndarray): Input normalized 1-D speech waveform.
        coeff (float): Pre-emphasis filter coefficient alpha (default: 0.97).

    Returns:
        np.ndarray: Pre-emphasized 1-D speech signal.
    """
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])


def framing_and_windowing(emphasized_signal, sr=16000, frame_size=0.025, frame_stride=0.010):
    """
    Task 2 (Item 5b): Segments the continuous speech signal into short-time overlapping
    quasi-stationary frames (25 ms window, 10 ms stride) and tapers each frame using a
    Hamming window to minimize spectral leakage prior to FFT.

    Args:
        emphasized_signal (np.ndarray): Pre-emphasized 1-D speech array.
        sr (int): Sampling rate in Hz (default: 16000).
        frame_size (float): Frame duration in seconds (default: 0.025 s -> 400 samples).
        frame_stride (float): Frame shift/hop in seconds (default: 0.010 s -> 160 samples).

    Returns:
        np.ndarray: 2-D array of Hamming-windowed frames with shape (num_frames, frame_length).
    """
    frame_length = int(round(frame_size * sr))   # 400 samples at 16 kHz (25 ms)
    frame_step = int(round(frame_stride * sr))   # 160 samples at 16 kHz (10 ms overlap stride)
    signal_length = len(emphasized_signal)

    # Calculate total number of frames and zero-pad the end so every frame is complete
    num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step)) + 1
    pad_signal_length = (num_frames - 1) * frame_step + frame_length
    zeros = np.zeros((pad_signal_length - signal_length,))
    pad_signal = np.append(emphasized_signal, zeros)

    # Construct 2-D index grid to slice overlapping frames vectorized without Python loops
    indices = (
        np.tile(np.arange(0, frame_length), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
    )
    frames = pad_signal[indices.astype(np.int32, copy=False)]

    # Multiply each frame by a Hamming window to taper discontinuities at frame edges
    hamming = np.hamming(frame_length)
    windowed_frames = frames * hamming
    return windowed_frames


def compute_fft_and_mel(windowed_frames, sr=16000, nfft=512, nfilt=26):
    """
    Task 2 (Items 6 & 7a): Performs frequency-domain analysis using an N-point Fast Fourier
    Transform (FFT) and maps the resulting power spectrum onto a triangular Mel-scale filterbank.

    Args:
        windowed_frames (np.ndarray): 2-D Hamming-windowed speech frames (num_frames, frame_length).
        sr (int): Sampling rate in Hz (default: 16000).
        nfft (int): FFT size in points (default: 512 -> 257 non-negative frequency bins).
        nfilt (int): Number of triangular Mel filterbank channels (default: 26).

    Returns:
        tuple:
            - pow_frames (np.ndarray): FFT power spectrum of shape (num_frames, nfft // 2 + 1).
            - log_fbank (np.ndarray): Log Mel-filterbank energies of shape (num_frames, nfilt).
    """
    # Compute 512-point real FFT magnitude and periodogram power spectrum P[k] = |X[k]|^2 / N
    mag_frames = np.absolute(np.fft.rfft(windowed_frames, nfft))
    pow_frames = (1.0 / nfft) * (mag_frames ** 2)

    # Convert frequency boundaries [0 Hz, Nyquist 8000 Hz] to perceptual Mel scale
    low_freq_mel = 0
    high_freq_mel = 2595 * np.log10(1 + (sr / 2) / 700.0)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, nfilt + 2)   # Equally spaced in Mel
    hz_points = 700 * (10 ** (mel_points / 2595.0) - 1)                # Map back to linear Hz
    bin_points = np.floor((nfft + 1) * hz_points / sr).astype(int)     # Map Hz to FFT bin indices

    # Build 26 overlapping triangular bandpass filters in the frequency domain
    fbank = np.zeros((nfilt, int(np.floor(nfft / 2 + 1))))
    for m in range(1, nfilt + 1):
        f_m_minus = bin_points[m - 1]  # Left filter edge bin
        f_m = bin_points[m]            # Center peak bin
        f_m_plus = bin_points[m + 1]   # Right filter edge bin

        # Rising slope from f_m_minus to f_m
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - f_m_minus) / max(1, (f_m - f_m_minus))
        # Falling slope from f_m to f_m_plus
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (f_m_plus - k) / max(1, (f_m_plus - f_m))

    # Project frame power spectra onto Mel filterbanks and apply logarithmic compression
    filter_banks = np.dot(pow_frames, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)  # Guard against log(0)
    log_fbank = np.log(filter_banks)
    return pow_frames, log_fbank


def extract_mfcc_features(signal, sr=16000, num_ceps=13, include_deltas=True):
    """
    Task 2 (Items 5–8): End-to-end acoustic feature extraction pipeline converting a 1-D
    speech waveform into a 39-dimensional MFCC + Delta + Double-Delta feature matrix:
      Pre-emphasis -> Framing -> Hamming Window -> 512-FFT -> 26 Mel Filterbanks -> DCT
      -> 13 Static MFCCs -> + 13 Delta (Δ) + 13 Double-Delta (ΔΔ) -> Utterance CMN.

    Args:
        signal (np.ndarray): Trimmed 1-D speech signal at 16 kHz.
        sr (int): Sampling rate in Hz (default: 16000).
        num_ceps (int): Number of static cepstral coefficients to retain (default: 13).
        include_deltas (bool): Whether to append Delta and Double-Delta features (default: True).

    Returns:
        tuple:
            - features_norm (np.ndarray): Normalized feature matrix of shape (num_frames, 39)
              (or (num_frames, 13) if include_deltas=False).
            - intermediates (dict): Dictionary of intermediate DSP signals & matrices for plotting.
    """
    # Step 5: Pre-emphasis filtering, 25 ms framing, and Hamming windowing
    emph = pre_emphasis(signal, coeff=0.97)
    frames = framing_and_windowing(emph, sr=sr)

    # Step 6: 512-point FFT frequency analysis and 26-band log Mel-filterbank energies
    pow_spec, log_fbank = compute_fft_and_mel(frames, sr=sr)

    # Step 7: Type-II Discrete Cosine Transform (DCT) decorrelates log-Mel energies into 13 static MFCCs
    mfcc = dct(log_fbank, type=2, axis=1, norm="ortho")[:, :num_ceps]

    # Step 8: Compute first-order Delta (velocity) and second-order Double-Delta (acceleration)
    if include_deltas:
        delta = librosa.feature.delta(mfcc.T, width=5).T
        delta2 = librosa.feature.delta(mfcc.T, order=2, width=5).T
        features = np.hstack((mfcc, delta, delta2))  # Concatenate into (num_frames, 39)
    else:
        features = mfcc

    # Apply utterance-level Cepstral Mean Normalization (CMN) to reduce channel/microphone bias
    mean = np.mean(features, axis=0, keepdims=True)
    features_norm = features - mean

    # Package intermediate representations for visualization in app.py (Task 2 tab)
    intermediates = {
        "emphasized": emph,
        "frames": frames,
        "power_spectrum": pow_spec,
        "log_mel": log_fbank,
        "mfcc_static": mfcc,
        "features_39d": features_norm,
    }
    return features_norm, intermediates