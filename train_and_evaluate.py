"""
================================================================================
Module Name  : train_and_evaluate.py
Course       : BITS Pilani WILP — Speech Processing (Assignment 1)
Group        : Group 10 (Sheetal Prakash Baranwal, Prashant Sharma, Nishant Choudhary)
Purpose      : End-to-End Acoustic Signal Analysis, HMM-GMM Model Training,
               Viterbi Decoding, and Unseen-Speaker Performance Evaluation.

Description  :
    Executes the complete offline machine learning and speech processing pipeline
    for the 7-command Smart Home Spoken Command Recognition System (`on`, `off`,
    `forward`, `stop`, `up`, `down`, `go`), generating all serialized models,
    evaluation tables, and diagnostic plots consumed by `app.py`:
      1. Task 1 — Speech Signal Analysis (`analyze_speech_signals`):
         - Computes utterance-level acoustic properties (Peak Amplitude, Duration,
           RMS Energy, Zero Crossing Rate, and Fundamental Pitch F0 via YIN)
           across all training files and exports `outputs/task1_acoustic_summary.csv`.
         - Generates a 4-panel diagnostic figure comparing time-domain waveform,
           voiced vs. unvoiced RMS/ZCR trajectories, STFT spectrogram, and 13
           static MFCCs (`outputs/task1_task2_signal_and_mfcc_analysis.png`).
      2. Task 3 — HMM-GMM Acoustic Modelling (`build_left_to_right_gmmhmm`,
         `train_hmm_gmm_models`):
         - Builds 7 independent 5-state Left-to-Right (Bakis) continuous-density
           HMMs with 4-component diagonal Gaussian Mixture Models (`n_mix=4`,
           `min_covar=0.05`) over 39-D MFCC + Delta + Double-Delta sequences.
         - Trains parameters via Baum-Welch Expectation-Maximization (EM) and
           serializes the trained model bundle to `models/hmm_gmm_models.pkl`.
      3. Task 4 — Viterbi Decoding & Performance Evaluation (`predict_command`,
         `evaluate_unseen_test_set`):
         - Performs length-normalized Viterbi decoding across all 7 models on
           unseen test speakers (`data/test/<cmd>/`).
         - Computes overall Recognition Accuracy, Word Error Rate (WER), per-class
           Precision/Recall/F1-Score, utterance-level predictions CSV
           (`outputs/task4_test_predictions.csv`), and the confusion matrix
           heatmap (`outputs/task4_confusion_matrix.png`).

Dependencies :
    - features.py : Provides `load_and_trim_audio()` and `extract_mfcc_features()`
    - numpy, pandas, matplotlib, soundfile, librosa, hmmlearn, scikit-learn
================================================================================
"""

import os
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import librosa
import librosa.display
from hmmlearn import hmm
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Import shared DSP preprocessing and 39-D MFCC feature extraction utilities
from features import load_and_trim_audio, extract_mfcc_features

warnings.filterwarnings("ignore")

# Target 7-command vocabulary and output directory setup
COMMANDS = ["on", "off", "forward", "stop", "up", "down", "go"]
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ==============================================================================
# TASK 1: Speech Signal Analysis & Visualization (Items 2, 3 & 4)
# ==============================================================================
def analyze_speech_signals():
    """
    Computes corpus-wide acoustic waveform properties (Mean Peak Amplitude, Duration,
    RMS Energy, Zero Crossing Rate, and Fundamental Pitch F0) across all training
    utterances, saves a per-command summary CSV, and generates a 4-panel time/
    frequency and MFCC diagnostic figure for the spoken command 'stop'.
    """
    print("\n--- TASK 1: Speech Signal Analysis & Voiced/Unvoiced Comparison ---")
    records = []

    # Iterate through all training recordings per command class
    for cmd in COMMANDS:
        files = sorted(glob.glob(os.path.join("data", "train", cmd, "*.wav")))
        for fp in files:
            # Read raw WAV first to capture true un-normalized peak amplitude
            raw_y, _ = sf.read(fp, dtype="float32")
            if raw_y.ndim > 1:
                raw_y = np.mean(raw_y, axis=1)
            raw_peak = float(np.max(np.abs(raw_y)))

            # Load normalized & trimmed audio for duration, energy, ZCR, and pitch
            y, sr = load_and_trim_audio(fp)
            duration = len(y) / sr
            rms = float(np.sqrt(np.mean(y ** 2)))
            zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

            # Estimate fundamental pitch F0 using YIN algorithm over human voice range (70–380 Hz)
            f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
            voiced_f0 = f0[(f0 > 70) & (f0 < 380)]
            mean_pitch = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0

            records.append({
                "Command": cmd,
                "File": os.path.basename(fp),
                "Mean_Peak_Amplitude": round(raw_peak, 4),
                "Duration_s": round(duration, 3),
                "RMS_Energy": round(rms, 4),
                "Mean_ZCR": round(zcr, 4),
                "Est_Pitch_Hz": round(mean_pitch, 1),
            })

    # Aggregate mean acoustic statistics per command and export to CSV
    df_stats = pd.DataFrame(records)
    summary = (
        df_stats.groupby("Command")[
            ["Mean_Peak_Amplitude", "Duration_s", "Est_Pitch_Hz", "RMS_Energy", "Mean_ZCR"]
        ]
        .mean()
        .round(4)
    )
    print(summary)
    summary.to_csv(os.path.join(OUTPUT_DIR, "task1_acoustic_summary.csv"))

    # Generate 4-panel visual analysis on a representative utterance of 'stop' (unvoiced /s/ + voiced /ɒ/)
    sample_stop = sorted(glob.glob("data/train/stop/*.wav"))[0]
    y_stop, sr = load_and_trim_audio(sample_stop)
    feats_stop, inter_stop = extract_mfcc_features(y_stop, sr)

    fig, axes = plt.subplots(4, 1, figsize=(11, 12))
    times = np.arange(len(y_stop)) / sr

    # Panel 1: Time-domain amplitude waveform
    axes[0].plot(times, y_stop, color="#1f77b4", linewidth=0.9)
    axes[0].set_title("Time-Domain Waveform of Spoken Command 'STOP' (Unvoiced /s/, /t/, /p/ + Voiced /ɒ/)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Normalized Amplitude")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Short-Time RMS Energy vs. Zero Crossing Rate (voiced vs. unvoiced discrimination)
    hop = 160
    rms_frames = librosa.feature.rms(y=y_stop, frame_length=400, hop_length=hop)[0]
    zcr_frames = librosa.feature.zero_crossing_rate(y=y_stop, frame_length=400, hop_length=hop)[0]
    t_frames = librosa.frames_to_time(np.arange(len(rms_frames)), sr=sr, hop_length=hop)

    axes[1].plot(t_frames, rms_frames / np.max(rms_frames), label="Normalized RMS Energy (High in Voiced Vowel)", color="green")
    axes[1].plot(t_frames, zcr_frames / np.max(zcr_frames), label="Normalized ZCR (High in Unvoiced Fricative /s/)", color="red", linestyle="--")
    axes[1].set_title("Voiced vs. Unvoiced Discrimination via RMS Energy and Zero Crossing Rate (ZCR)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Normalized Value")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Frequency-domain log-magnitude spectrogram (512-point FFT)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y_stop, n_fft=512, hop_length=160)), ref=np.max)
    img1 = librosa.display.specshow(D, sr=sr, hop_length=160, x_axis="time", y_axis="hz", ax=axes[2], cmap="magma")
    axes[2].set_title("Frequency-Domain Spectrogram (dB) — High-Freq Energy in /s/ vs Formants in /ɒ/")
    fig.colorbar(img1, ax=axes[2], format="%+2.0f dB")

    # Panel 4: 13 Static Mel-Frequency Cepstral Coefficients (MFCCs)
    img2 = librosa.display.specshow(inter_stop["mfcc_static"].T, sr=sr, hop_length=160, x_axis="time", ax=axes[3], cmap="viridis")
    axes[3].set_title("Extracted Mel-Frequency Cepstral Coefficients (13 Static MFCCs)")
    axes[3].set_ylabel("MFCC Index (1–13)")
    fig.colorbar(img2, ax=axes[3])

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "task1_task2_signal_and_mfcc_analysis.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved signal & MFCC visualization to: {plot_path}")


# ==============================================================================
# TASK 3: Left-to-Right HMM-GMM Acoustic Modelling (Items 9, 10, 11 & 13)
# ==============================================================================
def build_left_to_right_gmmhmm(n_states=5, n_mix=4, random_state=42):
    """
    Constructs a 5-state Left-to-Right (Bakis) continuous-density HMM-GMM with
    diagonal covariance regularization (`min_covar=0.05`) to model multi-speaker
    variations without covariance collapse.
    """
    model = hmm.GMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type="diag",
        min_covar=0.05,         # Diagonal covariance floor prevents singular variance collapse
        n_iter=35,              # Maximum Baum-Welch EM iterations
        tol=1e-2,               # Log-likelihood convergence threshold
        init_params="mcw",      # Initialize GMM means (m), covariances (c), and weights (w) via K-Means
        params="tmcw",          # Re-estimate transitions (t), means (m), covariances (c), and weights (w)
        random_state=random_state,
    )

    # Enforce deterministic Left-to-Right entry: utterance always begins in State 0 (π = [1, 0, 0, 0, 0])
    startprob = np.zeros(n_states)
    startprob[0] = 1.0
    model.startprob_ = startprob

    # Enforce upper-bidiagonal Left-to-Right transition matrix (self-loop 0.6, forward step 0.4)
    transmat = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        transmat[i, i] = 0.6
        transmat[i, i + 1] = 0.4
    transmat[n_states - 1, n_states - 1] = 1.0  # Absorbing final state
    model.transmat_ = transmat

    return model


def train_hmm_gmm_models(n_states=5, n_mix=4):
    """
    Trains one independent Left-to-Right HMM-GMM per spoken command using Baum-Welch
    Expectation-Maximization (EM) over concatenated 39-D MFCC feature sequences,
    and saves the trained model dictionary to `models/hmm_gmm_models.pkl`.
    """
    print("\n--- TASK 3: Training Left-to-Right HMM-GMM Acoustic Models (Baum-Welch EM) ---")
    models = {}

    for idx, cmd in enumerate(COMMANDS):
        train_files = sorted(glob.glob(os.path.join("data", "train", cmd, "*.wav")))
        sequences = []
        lengths = []

        # Extract 39-D MFCC observation sequences for every training recording of `cmd`
        for fp in train_files:
            y, sr = load_and_trim_audio(fp)
            feats, _ = extract_mfcc_features(y, sr, include_deltas=True)
            sequences.append(feats)
            lengths.append(len(feats))

        # Concatenate variable-length utterances into a single matrix with sequence `lengths`
        X_train = np.vstack(sequences)
        model = build_left_to_right_gmmhmm(n_states=n_states, n_mix=n_mix, random_state=42 + idx)

        # Run Baum-Welch EM training across all utterances of the current command
        model.fit(X_train, lengths)
        models[cmd] = model
        print(f"  Trained HMM-GMM for '{cmd:5s}' | Utterances: {len(train_files)} | Total Frames: {X_train.shape[0]} | Feature Dim: {X_train.shape[1]}")

    # Persist trained models and metadata for inference in `app.py`
    model_path = os.path.join(MODEL_DIR, "hmm_gmm_models.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"models": models, "commands": COMMANDS, "n_states": n_states, "n_mix": n_mix}, f)
    print(f"Saved trained HMM-GMM models to: {model_path}")
    return models


# ==============================================================================
# TASK 4: Viterbi Decoding & Performance Evaluation (Items 12, 14, 15, 16 & 17)
# ==============================================================================
def predict_command(models, features):
    """
    Task 3 (Item 12) & Task 4 (Item 14): Evaluates an input 39-D MFCC observation
    sequence against all 7 trained HMM-GMMs using the Viterbi algorithm, returning
    the highest-scoring command, length-normalized log-likelihoods, and optimal
    hidden state sequence q*.
    """
    scores = {}
    viterbi_paths = {}
    num_frames = len(features)

    for cmd, model in models.items():
        try:
            # Find single most likely hidden state sequence q* via Viterbi dynamic programming
            log_prob, state_seq = model.decode(features, algorithm="viterbi")
            # Normalize log-likelihood by utterance frame count T for duration-invariant scoring
            scores[cmd] = log_prob / max(1, num_frames)
            viterbi_paths[cmd] = state_seq
        except Exception:
            scores[cmd] = -1e9
            viterbi_paths[cmd] = []

    best_cmd = max(scores, key=scores.get)
    return best_cmd, scores, viterbi_paths[best_cmd]


def evaluate_unseen_test_set(models):
    """
    Task 4 (Items 14–16): Evaluates the trained HMM-GMM recognizer on unseen test
    speakers (`data/test/<cmd>/`), computes Command Accuracy, Word Error Rate (WER),
    and per-class Precision/Recall/F1-Score, and saves the utterance predictions CSV
    and confusion matrix heatmap.
    """
    print("\n--- TASK 4: Evaluation on Unseen Test Speaker Recordings ---")
    y_true = []
    y_pred = []
    rows = []

    # Decode every unseen test utterance across all 7 commands
    for cmd in COMMANDS:
        test_files = sorted(glob.glob(os.path.join("data", "test", cmd, "*.wav")))
        for fp in test_files:
            y, sr = load_and_trim_audio(fp)
            feats, _ = extract_mfcc_features(y, sr, include_deltas=True)
            pred_cmd, scores, viterbi_path = predict_command(models, feats)

            y_true.append(cmd)
            y_pred.append(pred_cmd)
            rows.append({
                "Test_File": os.path.basename(fp),
                "Reference": cmd,
                "Hypothesis": pred_cmd,
                "Correct": cmd == pred_cmd,
                "Viterbi_Norm_LogProb": round(scores[pred_cmd], 3),
                "Visited_States": str(list(np.unique(viterbi_path))),
            })

    # Export detailed utterance-level predictions and visited Viterbi states
    df_results = pd.DataFrame(rows)
    df_results.to_csv(os.path.join(OUTPUT_DIR, "task4_test_predictions.csv"), index=False)
    print(df_results.to_string(index=False))

    # Compute Isolated-Word Recognition Accuracy and Word Error Rate: WER = (S + D + I) / N
    N = len(y_true)
    substitutions = sum(1 for r, h in zip(y_true, y_pred) if r != h)
    deletions = 0   # Isolated-word classifier always emits 1 hypothesis per utterance
    insertions = 0  # Multi-word insertion does not occur in 1-to-1 command classification
    wer = ((substitutions + deletions + insertions) / N) * 100.0
    acc = accuracy_score(y_true, y_pred) * 100.0

    print("\n=== FINAL EVALUATION SUMMARY (UNSEEN SPEAKER) ===")
    print(f"Total Test Utterances (N) : {N}")
    print(f"Correct Recognitions      : {N - substitutions}")
    print(f"Substitutions (S)         : {substitutions}")
    print(f"Deletions (D)             : {deletions}")
    print(f"Insertions (I)            : {insertions}")
    print(f"Command Accuracy          : {acc:.2f}%")
    print(f"Word Error Rate (WER)     : {wer:.2f}%")

    print("\nPer-Command Classification Report:")
    print(classification_report(y_true, y_pred, target_names=COMMANDS, zero_division=0))

    # Generate and save the 7x7 Confusion Matrix heatmap
    cm = confusion_matrix(y_true, y_pred, labels=COMMANDS)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(f"HMM-GMM Spoken Command Confusion Matrix (Accuracy: {acc:.1f}%, WER: {wer:.1f}%)")
    fig.colorbar(im, ax=ax)
    tick_marks = np.arange(len(COMMANDS))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(COMMANDS, rotation=45)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(COMMANDS)

    # Annotate each matrix cell with exact utterance counts
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("Reference Command (Ground Truth)")
    ax.set_xlabel("Hypothesis Command (Predicted)")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "task4_confusion_matrix.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix plot to: {cm_path}")


if __name__ == "__main__":
    analyze_speech_signals()
    trained_models = train_hmm_gmm_models(n_states=5, n_mix=4)
    evaluate_unseen_test_set(trained_models)