"""
================================================================================
Module Name  : app.py
Course       : BITS Pilani WILP — Speech Processing (Assignment 1)
Group        : Group 10 (Sheetal Prakash Baranwal, Prashant Sharma, Nishant Choudhary)
Purpose      : Interactive Streamlit Web Application for a Smart Home Spoken
               Command Recognition System using Left-to-Right 5-State HMM-GMM
               acoustic models and 39-dimensional MFCC features.
================================================================================
"""

import os
import glob
import pickle
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import soundfile as sf
import librosa.display
from sklearn.metrics import accuracy_score, classification_report

from features import load_and_trim_audio, extract_mfcc_features
from train_and_evaluate import predict_command

st.set_page_config(page_title="Group 10 | Smart Home HMM-GMM Voice Command System", layout="wide")

# ==============================================================================
# CUSTOM CSS STYLING & COURSE / GROUP 10 HEADER BANNER
# ==============================================================================
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.5rem !important;
        }
        .nav-row-container {
            background-color: #E8EEF5;
            padding: 10px 12px;
            border-radius: 10px;
            border: 1.5px solid #CBD5E1;
            margin-bottom: 14px;
        }
        div[data-testid="stButton"] > button {
            width: 100%;
            border-radius: 7px;
            padding: 8px 12px;
            font-weight: 600;
            border: 1px solid #CBD5E1;
            transition: all 0.15s ease;
        }
    </style>

    <!-- Course Title and Group 10 Member Contribution Table -->
    <div style="background-color:#17365D; padding:24px 22px 18px 22px; border-radius:8px; margin-bottom:14px; color:white;">
        <div style="font-size:14px; letter-spacing:0.6px; color:#BAD6F7; font-weight:600;">
            BITS - Pilani WILP &nbsp;|&nbsp; Speech Processing &nbsp;|&nbsp; Assignment 1
        </div>
        <h2 style="margin:4px 0 12px 0; color:white; font-size:24px; font-weight:700;">
            Smart Home Spoken Command Recognition (HMM-GMM)
        </h2>
        <table style="width:100%; border-collapse:collapse; font-size:13.5px; color:#F8FAFC; background-color:#1E4270; border-radius:6px; overflow:hidden;">
            <thead>
                <tr style="background-color:#102744; color:#BAD6F7; text-align:left;">
                    <th style="padding:7px 12px; border-bottom:1px solid #365F91;">Group</th>
                    <th style="padding:7px 12px; border-bottom:1px solid #365F91;">Member Name</th>
                    <th style="padding:7px 12px; border-bottom:1px solid #365F91;">BITS ID</th>
                    <th style="padding:7px 12px; border-bottom:1px solid #365F91; text-align:center;">Contribution</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E;">Group 10</td>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E; font-weight:600;">SHEETAL PRAKASH BARANWAL</td>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E; color:#F8FAFC;">2025AA05353</td>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E; text-align:center; font-weight:600; color:#86EFAC;">100%</td>
                </tr>
                <tr>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E;">Group 10</td>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E; font-weight:600;">PRASHANT SHARMA</td>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E; color:#F8FAFC;">2025AA05345</td>
                    <td style="padding:6px 12px; border-bottom:1px solid #2B547E; text-align:center; font-weight:600; color:#86EFAC;">100%</td>
                </tr>
                <tr>
                    <td style="padding:6px 12px;">Group 10</td>
                    <td style="padding:6px 12px; font-weight:600;">NISHANT CHOUDHARY</td>
                    <td style="padding:6px 12px; color:#F8FAFC;">2025AB05013</td>
                    <td style="padding:6px 12px; text-align:center; font-weight:600; color:#86EFAC;">100%</td>
                </tr>
            </tbody>
        </table>
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.path.join("models", "hmm_gmm_models.pkl")


@st.cache_resource
def load_models(model_mtime: float):
    """Load pre-trained HMM-GMM models; automatically invalidates if file mtime changes."""
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def get_available_samples(command_list):
    """Collect up to 10 sample .wav file paths per command directly from test/train folders."""
    samples = {}
    for cmd in command_list:
        files = sorted(glob.glob(os.path.join("data", "test", cmd, "*.wav")))
        if not files:
            files = sorted(glob.glob(os.path.join("data", "train", cmd, "*.wav")))[:5]
        if files:
            samples[cmd] = files[:10]
    return samples


def get_split_counts(command_list):
    """Count exact training and unseen-test WAV files and speaker overlap per command."""
    rows = []
    for cmd in command_list:
        tr_files = glob.glob(os.path.join("data", "train", cmd, "*.wav"))
        te_files = glob.glob(os.path.join("data", "test", cmd, "*.wav"))
        tr_spks = {os.path.basename(p).split("_nohash_")[0] for p in tr_files}
        te_spks = {os.path.basename(p).split("_nohash_")[0] for p in te_files}
        rows.append({
            "Command": cmd,
            "Train_WAVs": len(tr_files),
            "Test_WAVs": len(te_files),
            "Train_Speakers": len(tr_spks),
            "Test_Speakers": len(te_spks),
            "Overlap_Speakers": len(tr_spks.intersection(te_spks)),
        })
    return pd.DataFrame(rows)


if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found! Please run `python train_and_evaluate.py` first.")
    st.stop()

bundle = load_models(os.path.getmtime(MODEL_PATH))
if bundle is None:
    st.error("Unable to load trained model bundle from `models/hmm_gmm_models.pkl`.")
    st.stop()

models = bundle["models"]
commands = bundle["commands"]
n_states = bundle.get("n_states", 5)
n_mix = bundle.get("n_mix", 4)
sample_bank = get_available_samples(commands)
df_split = get_split_counts(commands)

if "device_status" not in st.session_state:
    st.session_state.device_status = {
        "Power": "OFF",
        "Motor/Routine": "STOPPED",
        "Level/Blinds": "NEUTRAL",
    }

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "home"

TAB_LABELS = {
    "home": "🏠 Home (Live - Smart Home)",
    "t1": "📊 Task 1: Speech Data Collection and Signal Analysis",
    "t2": "🎛️ Task 2: Preprocessing and Acoustic Feature Extraction",
    "t3": "🧠 Task 3: HMM-GMM Acoustic Modelling",
    "t4": "📈 Task 4: Recognition and Performance Evaluation",
    "overview": "🗂️ Model, Data & Outputs",
}

# ==============================================================================
# TWO-ROW NAVIGATION BAR (ROW 1: HOME, TASK 1, TASK 2 | ROW 2: TASK 3, TASK 4, MODEL & DATA)
# ==============================================================================
st.markdown('<div class="nav-row-container">', unsafe_allow_html=True)

row1_keys = ["home", "t1", "t2"]
r1_cols = st.columns(3)
for idx, key in enumerate(row1_keys):
    is_active = st.session_state.active_tab == key
    if r1_cols[idx].button(
        TAB_LABELS[key],
        key=f"nav_btn_{key}",
        type="primary" if is_active else "secondary",
    ):
        st.session_state.active_tab = key
        st.rerun()

row2_keys = ["t3", "t4", "overview"]
r2_cols = st.columns(3)
for idx, key in enumerate(row2_keys):
    is_active = st.session_state.active_tab == key
    if r2_cols[idx].button(
        TAB_LABELS[key],
        key=f"nav_btn_{key}",
        type="primary" if is_active else "secondary",
    ):
        st.session_state.active_tab = key
        st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

current_tab = st.session_state.active_tab

# ==============================================================================
# TAB 1: HOME (LIVE SMART-HOME VOICE RECOGNIZER)
# ==============================================================================
if current_tab == "home":
    st.markdown(
        "**Vocabulary:** `on`, `off`, `forward`, `stop`, `up`, `down`, `go` &nbsp;|&nbsp; "
        f"**Acoustic Model:** Left-to-Right {n_states}-State HMM with {n_mix}-Mixture Diagonal GMM & 39-D MFCCs"
    )

    col_input, col_status = st.columns([1.35, 1])

    with col_input:
        st.subheader("1. Give a Voice Command")
        input_mode = st.radio(
            "Select Input Source:",
            ["Select Sample Command", "Record via Microphone", "Upload .WAV File"],
            horizontal=True,
        )

        audio_bytes = None
        if input_mode == "Select Sample Command":
            if not sample_bank:
                st.warning("No sample .wav files found in `data/test/` or `data/train/`.")
            else:
                sc1, sc2 = st.columns(2)
                with sc1:
                    chosen_cmd = st.selectbox("Choose Command Category:", list(sample_bank.keys()), key="home_cmd")
                with sc2:
                    cmd_files = sample_bank[chosen_cmd]
                    chosen_file = st.selectbox(
                        "Choose Sample Audio File:",
                        cmd_files,
                        format_func=lambda p: os.path.basename(p),
                        key="home_file",
                    )
                if chosen_file and os.path.exists(chosen_file):
                    with open(chosen_file, "rb") as f:
                        audio_bytes = f.read()
                    st.audio(audio_bytes, format="audio/wav")

        elif input_mode == "Record via Microphone":
            audio_file = st.audio_input(
                "Click microphone and speak one command ('on', 'off', 'forward', 'stop', 'up', 'down', 'go'):"
            )
            if audio_file is not None:
                audio_bytes = audio_file.read()
                st.caption("Recorded Audio Playback:")
                st.audio(audio_bytes, format="audio/wav")

        else:
            uploaded = st.file_uploader("Upload a 16 kHz / mono WAV file", type=["wav"])
            if uploaded is not None:
                audio_bytes = uploaded.read()
                st.caption("Uploaded Audio Playback:")
                st.audio(audio_bytes, format="audio/wav")

    with col_status:
        st.subheader("2. Smart Home Simulated Controller")
        st.info("Recognized commands automatically update the virtual smart-home state below.")
        status_placeholder = st.empty()

    def render_device_metrics():
        with status_placeholder.container():
            s1, s2, s3 = st.columns(3)
            s1.metric("Main Power", st.session_state.device_status["Power"])
            s2.metric("System State", st.session_state.device_status["Motor/Routine"])
            s3.metric("Position", st.session_state.device_status["Level/Blinds"])

    render_device_metrics()

    if audio_bytes is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            y, sr = load_and_trim_audio(tmp_path)
            if y is None or len(y) == 0:
                raise ValueError("Audio contains no usable speech.")

            feats, inter = extract_mfcc_features(y, sr, include_deltas=True)
            if feats is None or feats.shape[0] == 0:
                raise ValueError("No acoustic features extracted.")

            pred_cmd, scores, viterbi_path = predict_command(models, feats)

            if pred_cmd == "on":
                st.session_state.device_status["Power"] = "ON"
            elif pred_cmd == "off":
                st.session_state.device_status["Power"] = "OFF"
                st.session_state.device_status["Motor/Routine"] = "STOPPED"
            elif pred_cmd == "forward":
                st.session_state.device_status["Power"] = "ON"
                st.session_state.device_status["Motor/Routine"] = "MOVING FORWARD"
            elif pred_cmd == "stop":
                st.session_state.device_status["Motor/Routine"] = "STOPPED"
            elif pred_cmd == "up":
                st.session_state.device_status["Power"] = "ON"
                st.session_state.device_status["Level/Blinds"] = "UP"
            elif pred_cmd == "down":
                st.session_state.device_status["Power"] = "ON"
                st.session_state.device_status["Level/Blinds"] = "DOWN"
            elif pred_cmd == "go":
                st.session_state.device_status["Power"] = "ON"
                st.session_state.device_status["Motor/Routine"] = "ACTIVE (GO)"

            render_device_metrics()
            st.success(f"### Recognized Spoken Command: **{pred_cmd.upper()}**")

            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.markdown("**Viterbi Normalized Log-Likelihood Scores**")
                score_df = pd.DataFrame({
                    "Command": list(scores.keys()),
                    "Viterbi_Norm_LogProb": [round(v, 3) for v in scores.values()],
                }).sort_values(by="Viterbi_Norm_LogProb", ascending=False)
                st.dataframe(score_df, use_container_width=True, hide_index=True)
                st.caption(f"Viterbi Hidden State Path q* ({len(viterbi_path)} frames): `{list(viterbi_path)}`")

            with c2:
                st.markdown("**Real-Time Acoustic & MFCC Inspection**")
                fig, axes = plt.subplots(2, 1, figsize=(7, 4.5))
                times = np.arange(len(y)) / sr
                axes[0].plot(times, y, color="#1f77b4")
                axes[0].set_title(f"Trimmed Speech Waveform ('{pred_cmd.upper()}')")
                axes[0].set_xlabel("Time (s)")
                axes[0].set_ylabel("Amplitude")

                img = librosa.display.specshow(inter["mfcc_static"].T, sr=sr, hop_length=160, x_axis="time", ax=axes[1], cmap="viridis")
                axes[1].set_title("13 Static MFCCs")
                axes[1].set_ylabel("MFCC Coeff")
                fig.colorbar(img, ax=axes[1])
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        except Exception as e:
            st.error(f"Unable to process audio: {e}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

# ==============================================================================
# TAB 2: TASK 1 - SPEECH DATA COLLECTION AND SIGNAL ANALYSIS (ITEMS 1 - 4)
# ==============================================================================
elif current_tab == "t1":
    st.subheader("Task 1: Speech Data Collection and Signal Analysis")

    tot_tr_t1 = int(df_split["Train_WAVs"].sum())
    tot_te_t1 = int(df_split["Test_WAVs"].sum())
    tot_ov_t1 = int(df_split["Overlap_Speakers"].sum())

    st.markdown(
        f"""
        #### 1. Multi-Speaker Speech Data Collection
        - Collected from *Google Speech Commands v0.02* (16 kHz mono WAV) across distinct speakers (**{tot_tr_t1:,} training recordings** + **{tot_te_t1:,} test recordings** with **{tot_ov_t1} overlapping speakers** across 7 commands: `on`, `off`, `forward`, `stop`, `up`, `down`, `go`).
        """
    )

    t1_csv = os.path.join("outputs", "task1_acoustic_summary.csv")
    if os.path.exists(t1_csv):
        st.markdown("#### 2. Corpus-Wide Waveform Property Analysis (Amplitude, Duration, Pitch, Energy & ZCR)")
        df_t1 = pd.read_csv(t1_csv)
        if "Mean_Peak_Amplitude" not in df_t1.columns:
            amp_map = {}
            for cmd_name in df_t1["Command"]:
                wavs = sorted(glob.glob(os.path.join("data", "train", str(cmd_name), "*.wav")))[:300]
                peaks = []
                for w in wavs:
                    try:
                        raw_y, _ = sf.read(w, dtype="float32")
                        peaks.append(float(np.max(np.abs(raw_y))))
                    except Exception:
                        pass
                amp_map[cmd_name] = round(float(np.mean(peaks)), 4) if peaks else 1.0000
            df_t1["Mean_Peak_Amplitude"] = df_t1["Command"].map(amp_map)

        df_t1_ordered = df_t1[[
            "Command",
            "Mean_Peak_Amplitude",
            "Duration_s",
            "Est_Pitch_Hz",
            "RMS_Energy",
            "Mean_ZCR",
        ]].rename(columns={
            "Mean_Peak_Amplitude": "Amplitude (Mean Peak)",
            "Duration_s": "Duration (s)",
            "Est_Pitch_Hz": "Pitch F0 (Hz)",
            "RMS_Energy": "Energy (RMS)",
            "Mean_ZCR": "Zero Crossing Rate (ZCR)",
        })
        st.dataframe(df_t1_ordered, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 2, 3 & 4. Interactive Sample Analysis: Waveform Properties, Voiced/Unvoiced Characteristics & Time/Frequency Plots")

    if sample_bank:
        t1_c1, t1_c2 = st.columns(2)
        with t1_c1:
            t1_cmd = st.selectbox(
                "Select Command Sample to Inspect (try 'stop' for unvoiced /s/ vs 'go' for voiced vowel):",
                list(sample_bank.keys()),
                index=list(sample_bank.keys()).index("stop") if "stop" in sample_bank else 0,
                key="t1_cmd",
            )
        with t1_c2:
            t1_file = st.selectbox(
                "Select Speaker Recording:",
                sample_bank[t1_cmd],
                format_func=lambda p: os.path.basename(p),
                key="t1_file",
            )

        if t1_file and os.path.exists(t1_file):
            with open(t1_file, "rb") as f:
                st.audio(f.read(), format="audio/wav")

            raw_y_t1, _ = sf.read(t1_file, dtype="float32")
            raw_peak_amp = float(np.max(np.abs(raw_y_t1)))
            y_t1, sr_t1 = load_and_trim_audio(t1_file)
            dur_s = len(y_t1) / sr_t1
            rms_frames = librosa.feature.rms(y=y_t1, frame_length=400, hop_length=160)[0]
            zcr_frames = librosa.feature.zero_crossing_rate(y=y_t1, frame_length=400, hop_length=160)[0]
            f0 = librosa.yin(y_t1, fmin=65, fmax=400, sr=sr_t1)
            voiced_f0 = f0[(f0 > 70) & (f0 < 380)]
            est_pitch = float(np.median(voiced_f0)) if len(voiced_f0) > 0 else 0.0

            st.markdown("**2. Waveform Properties (Amplitude, Duration, Pitch, Energy & ZCR):**")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Amplitude (Peak)", f"{raw_peak_amp:.4f}")
            m2.metric("Duration", f"{dur_s:.3f} s")
            m3.metric("Pitch (F0)", f"{est_pitch:.1f} Hz")
            m4.metric("Energy (RMS)", f"{np.mean(rms_frames):.4f}")
            m5.metric("Zero Crossing Rate", f"{np.mean(zcr_frames):.4f}")

            fig_t1, ax = plt.subplots(3, 1, figsize=(10, 7.5))
            times = np.arange(len(y_t1)) / sr_t1
            frame_times = librosa.frames_to_time(np.arange(len(rms_frames)), sr=sr_t1, hop_length=160)

            ax[0].plot(times, y_t1, color="#17365D", linewidth=0.9)
            ax[0].set_title(f"4a. Time-Domain Representation (Waveform) — Command: '{t1_cmd.upper()}' ({os.path.basename(t1_file)})")
            ax[0].set_ylabel("Normalized Amplitude")
            ax[0].set_xlabel("Time (s)")
            ax[0].grid(alpha=0.25)

            ax[1].plot(frame_times, rms_frames / (np.max(rms_frames) + 1e-8), label="Normalized RMS Energy (High = Voiced)", color="#16A34A", linewidth=1.8)
            ax[1].plot(frame_times, zcr_frames / (np.max(zcr_frames) + 1e-8), label="Normalized ZCR (High = Unvoiced Fricative)", color="#DC2626", linestyle="--", linewidth=1.5)
            unvoiced_mask = (zcr_frames > 0.14) & (rms_frames < 0.5 * np.max(rms_frames))
            ax[1].fill_between(frame_times, 0, 1, where=unvoiced_mask, color="#FCA5A5", alpha=0.35, label="Detected Unvoiced Region")
            ax[1].set_title("3. Voiced vs. Unvoiced Characteristics (Short-Time Energy vs. Zero Crossing Rate)")
            ax[1].set_ylabel("Normalized Magnitude")
            ax[1].set_xlabel("Time (s)")
            ax[1].legend(loc="upper right", fontsize=8.5)
            ax[1].grid(alpha=0.25)

            N_dft = len(y_t1)
            dft_mag = np.abs(np.fft.rfft(y_t1 * np.hanning(N_dft)))
            freqs = np.fft.rfftfreq(N_dft, d=1.0 / sr_t1)
            ax[2].plot(freqs, dft_mag, color="#17365D", linewidth=1.0)
            ax[2].fill_between(freqs, dft_mag, color="#365F91", alpha=0.2)
            ax[2].set_title(f"4b. Frequency-Domain Representation: Discrete Fourier Transform (DFT) Magnitude Spectrum — '{t1_cmd.upper()}'")
            ax[2].set_xlabel("Frequency (Hz)")
            ax[2].set_ylabel("DFT Magnitude |X[k]|")
            ax[2].set_xlim(0, sr_t1 / 2)
            ax[2].grid(alpha=0.25)

            plt.tight_layout()
            st.pyplot(fig_t1)
            plt.close(fig_t1)

            st.info(
                """
                **3 & 4. Voiced/Unvoiced & Time/Frequency Domain Interpretation:**
                - **3. Voiced vs. Unvoiced Characteristics:** Voiced vowels (e.g., `/oʊ/` in *go*, `/ɒ/` in *stop*) show periodic glottal pulses with high RMS energy and low ZCR (< 0.08). Unvoiced consonants (shaded red, such as `/s/` in *stop* or `/f/` in *off*/*forward*) exhibit aperiodic noise waveforms with low RMS energy and high ZCR (> 0.14).
                - **4. Time-Domain & Frequency-Domain DFT Spectrum:** Unvoiced fricatives concentrate broadband energy above **3,500 Hz** in the DFT spectrum, whereas voiced vowels display clear low-frequency harmonic peaks and vocal-tract formant bands ($F_1, F_2, F_3$) below **3,000 Hz**.
                """
            )

# ==============================================================================
# TAB 3: TASK 2 - PREPROCESSING AND ACOUSTIC FEATURE EXTRACTION (ITEMS 5 - 8)
# ==============================================================================
elif current_tab == "t2":
    st.subheader("Task 2: Preprocessing and Acoustic Feature Extraction")
    st.markdown(
        """
        Each audio recording passes through a 4-stage DSP pipeline (`features.py`) before HMM-GMM training:
        - **5. Pre-Emphasis, Framing & Hamming Windowing:** Applies pre-emphasis ($y[n] = x[n] - 0.97 x[n-1]$) to boost high-frequency consonant energy, segments audio into $25\\text{ ms}$ frames ($400$ samples at $16\\text{ kHz}$) with $10\\text{ ms}$ stride ($160$ samples), and tapers each frame with a Hamming window to suppress spectral leakage.
        - **6. Frequency Analysis Using FFT:** Computes a $512$-point Fast Fourier Transform (FFT) per windowed frame to obtain the magnitude/power spectrum.
        - **7. Extract Mel-Frequency Cepstral Coefficients (MFCCs):** Maps the FFT power spectrum onto $26$ triangular Mel filterbanks ($0\\text{–}8000\\text{ Hz}$), applies log compression, and performs Discrete Cosine Transform (DCT) to extract **$13$ static MFCCs** ($c_0 \\dots c_{12}$).
        - **8. Dynamic Derivatives (Delta $\\Delta$ & Double-Delta $\\Delta\\Delta$):** Appends first-order ($\\Delta$) and second-order ($\\Delta\\Delta$) temporal derivatives + Cepstral Mean Normalization (CMN), forming a **$39$-dimensional feature vector** per frame.
        """
    )

    if sample_bank:
        st.markdown(
            """
            <div style="background-color:#E8EEF5; border-left:5px solid #17365D; padding:10px 14px; border-radius:6px; margin:10px 0 6px 0;">
                <span style="color:#17365D; font-weight:700; font-size:15.5px;">
                    🎯 Select Command to Visualize Steps 5, 6, 7 &amp; 8 (Preprocessing, FFT &amp; 39-D MFCCs):
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        t2_cmd = st.selectbox(
            "Select Command to Visualize Preprocessing, FFT & 39-D MFCCs:",
            list(sample_bank.keys()),
            key="t2_cmd",
            label_visibility="collapsed",
        )
        t2_file = sample_bank[t2_cmd][0]
        y_t2, sr_t2 = load_and_trim_audio(t2_file)
        feats_39, inter_t2 = extract_mfcc_features(y_t2, sr_t2, include_deltas=True)

        st.caption(f"Extracted Feature Matrix Shape for `{os.path.basename(t2_file)}`: **{feats_39.shape[0]} frames × {feats_39.shape[1]} dimensions** (13 MFCC + 13 Δ + 13 ΔΔ)")

        st.markdown("#### 5 & 6. Pre-Emphasis, Framing, Hamming Windowing & Frequency Analysis Using FFT")
        y_pre = np.append(y_t2[0], y_t2[1:] - 0.97 * y_t2[:-1])
        mid_start = max(0, len(y_pre) // 2 - 200)
        frame_raw = y_pre[mid_start : mid_start + 400]
        if len(frame_raw) < 400:
            frame_raw = np.pad(frame_raw, (0, 400 - len(frame_raw)))
        frame_hamming = frame_raw * np.hamming(400)
        fft_mag = np.abs(np.fft.rfft(frame_hamming, n=512))
        fft_freqs = np.fft.rfftfreq(512, d=1.0 / sr_t2)

        fig_dsp, ax_dsp = plt.subplots(1, 3, figsize=(12, 3.0))
        ax_dsp[0].plot(np.arange(len(y_pre)) / sr_t2, y_pre, color="#17365D", linewidth=0.8)
        ax_dsp[0].set_title("5a. Pre-Emphasized Signal (α=0.97)")
        ax_dsp[0].set_xlabel("Time (s)")
        ax_dsp[0].set_ylabel("Amplitude")
        ax_dsp[0].grid(alpha=0.25)

        ax_dsp[1].plot(frame_raw, label="Pre-emphasized Frame", color="#94A3B8", linestyle="--")
        ax_dsp[1].plot(frame_hamming, label="Hamming Windowed (25 ms)", color="#16A34A", linewidth=1.3)
        ax_dsp[1].set_title("5b. 25 ms Frame & Hamming Window")
        ax_dsp[1].set_xlabel("Sample Index (0–399)")
        ax_dsp[1].legend(fontsize=8)
        ax_dsp[1].grid(alpha=0.25)

        ax_dsp[2].plot(fft_freqs, fft_mag, color="#DC2626", linewidth=1.1)
        ax_dsp[2].set_title("6. 512-Point FFT Magnitude Spectrum")
        ax_dsp[2].set_xlabel("Frequency (Hz)")
        ax_dsp[2].set_ylabel("|X[k]|")
        ax_dsp[2].grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_dsp)
        plt.close(fig_dsp)

        st.success("✅ **6. Frequency analysis using FFT done** — Executed in program: `features.py` (`extract_mfcc_features()`), invoked by `train_and_evaluate.py` and `app.py`.")

        st.markdown("#### 7 & 8. Mel-Frequency Cepstral Coefficients (MFCC), Delta (Δ) & Double-Delta (ΔΔ)")
        fig_t2, axes_t2 = plt.subplots(1, 3, figsize=(12, 3.6))
        titles = ["7. 13 Static MFCCs (c0–c12)", "8a. 13 First-Order Delta (Δ)", "8b. 13 Double-Delta (ΔΔ)"]
        mats = [feats_39[:, :13].T, feats_39[:, 13:26].T, feats_39[:, 26:39].T]
        for idx in range(3):
            im = librosa.display.specshow(mats[idx], sr=sr_t2, hop_length=160, x_axis="time", ax=axes_t2[idx], cmap="viridis")
            axes_t2[idx].set_title(titles[idx])
            axes_t2[idx].set_ylabel("Coefficient Index" if idx == 0 else "")
            fig_t2.colorbar(im, ax=axes_t2[idx])
        plt.tight_layout()
        st.pyplot(fig_t2)
        plt.close(fig_t2)

        st.info(
            """
            **8. Purpose of Delta ($\\Delta$) and Double-Delta ($\\Delta\\Delta$) Features:**
            - **Static MFCCs (13-D)** capture only the instantaneous vocal-tract shape within a single $25\\text{ ms}$ stationary frame.
            - **Delta ($\\Delta$, 13-D)** measures the first-order temporal derivative (cepstral velocity) across adjacent frames, capturing formant transitions and coarticulation (e.g., `/aʊ/` glide in *down*).
            - **Double-Delta ($\\Delta\\Delta$, 13-D)** measures second-order cepstral acceleration, capturing abrupt articulatory onsets and plosive releases (e.g., `/t/`, `/p/` in *stop*).
            """
        )

# ==============================================================================
# TAB 4: TASK 3 - HMM-GMM ACOUSTIC MODELLING (ITEMS 9 - 13)
# ==============================================================================
elif current_tab == "t3":
    st.subheader("Task 3: HMM-GMM Acoustic Modelling")

    st.markdown(
        """
        #### 9. Design of HMM-Based Acoustic Model for Spoken Commands
        - **Whole-Word Acoustic Modelling:** We construct $W = 7$ independent **Left-to-Right (Bakis) Continuous-Density HMM-GMMs**, $\\Lambda = \\{\\lambda_{\\text{on}}, \\lambda_{\\text{off}}, \\lambda_{\\text{forward}}, \\lambda_{\\text{stop}}, \\lambda_{\\text{up}}, \\lambda_{\\text{down}}, \\lambda_{\\text{go}}\\}$, implemented in `train_and_evaluate.py` using `hmmlearn.hmm.GMMHMM`.
        - **Why Left-to-Right Topology:** Speech unfolds strictly forward in time without backward phonetic jumps. Enforcing $a_{ij} = 0$ for $j < i$ and $j > i + 1$ guarantees that hidden states traverse sequentially from onset ($s_0$) through nucleus ($s_1, s_2, s_3$) to coda ($s_4$).
        """
    )

    st.markdown(
        """
        #### 10. Hidden States, Observations, Initial-State, Transition & Emission Probabilities
        Each command model $\\lambda_w = (S, \\mathbf{O}, \\boldsymbol{\\pi}, \\mathbf{A}, \\mathbf{B})$ is formally defined by five elements:
        - **Hidden States ($S = \\{s_0, s_1, s_2, s_3, s_4\\}$, $N = 5$):** Unobservable sub-word acoustic-phonetic segments (silence/onset $\\rightarrow$ initial consonant $\\rightarrow$ vowel nucleus $\\rightarrow$ transition $\\rightarrow$ final release/coda).
        - **Observations ($\\mathbf{O} = \\{\\mathbf{o}_1, \\mathbf{o}_2, \\dots, \\mathbf{o}_T\\}$):** The sequence of continuous **$39$-dimensional MFCC feature vectors** ($\\mathbf{o}_t \\in \\mathbb{R}^{39}$, comprising $13$ static MFCCs $+ 13\\,\\Delta + 13\\,\\Delta\\Delta$) extracted every $10\\text{ ms}$.
        - **Initial-State Probabilities ($\\boldsymbol{\\pi} = [\\pi_0, \\dots, \\pi_4]$):** Deterministic Left-to-Right entry $\\boldsymbol{\\pi} = [1.0, 0.0, 0.0, 0.0, 0.0]^\\top$, requiring every utterance to start in State $s_0$.
        - **Transition Probabilities ($\\mathbf{A} = [a_{ij}]_{5 \\times 5}$):** Probability $a_{ij} = P(q_{t+1} = s_j \\mid q_t = s_i)$ of remaining in the current phonetic state ($a_{ii}$, modeling speaking-rate duration elasticity) or advancing to the next state ($a_{i,i+1} = 1 - a_{ii}$).
        - **Emission Probabilities ($\\mathbf{B} = \\{b_j(\\mathbf{o}_t)\\}_{j=0}^{4}$):** Continuous probability density of observing acoustic vector $\\mathbf{o}_t$ while in hidden state $s_j$.
        """
    )

    st.markdown(
        """
        #### 11. Gaussian Mixture Model (GMM) for Acoustic Feature Vectors
        - Because recordings come from many male and female speakers with different pitches, accents, and vocal-tract lengths, a single Gaussian cannot capture multi-modal feature clusters in $\\mathbb{R}^{39}$.
        - Each hidden state $s_j$ models $b_j(\\mathbf{o}_t)$ using an **$M = 4$ component diagonal-covariance Gaussian Mixture Model**:
        $$b_j(\\mathbf{o}_t) = \\sum_{m=1}^{4} c_{jm}\\,\\mathcal{N}(\\mathbf{o}_t; \\boldsymbol{\\mu}_{jm}, \\boldsymbol{\\Sigma}_{jm}), \\quad \\text{where } \\sum_{m=1}^{4} c_{jm} = 1,\\; c_{jm} \\ge 0$$
        - **Parameters per State:** Mixture weights $c_{jm}$, $39$-D mean vectors $\\boldsymbol{\\mu}_{jm}$, and diagonal covariance matrices $\\boldsymbol{\\Sigma}_{jm} = \\text{diag}(\\sigma_{jm,1}^2, \\dots, \\sigma_{jm,39}^2)$ (regularized with `min_covar = 0.05` to prevent singular variance collapse).
        """
    )

    st.markdown("##### Inspect Learned Initial ($\\pi$), Transition ($A$), and GMM Weights ($c_{jm}$) from `models/hmm_gmm_models.pkl`")
    sel_hmm_cmd = st.selectbox("Select Trained Command Model:", commands, key="t3_cmd")
    hmm_obj = models[sel_hmm_cmd]

    col_pi, col_a, col_w = st.columns([0.6, 1.2, 1.2])
    with col_pi:
        st.markdown(f"**Initial Vector $\\boldsymbol{{\\pi}}$ (`'{sel_hmm_cmd}'`)**")
        df_pi = pd.DataFrame({
            "State": [f"State {i}" for i in range(hmm_obj.n_components)],
            "π_i": np.round(hmm_obj.startprob_, 4),
        })
        st.dataframe(df_pi, use_container_width=True, hide_index=True)

    with col_a:
        st.markdown(f"**Transition Matrix $A$ (`'{sel_hmm_cmd}'`)**")
        df_trans = pd.DataFrame(
            np.round(hmm_obj.transmat_, 4),
            index=[f"S{i}" for i in range(hmm_obj.n_components)],
            columns=[f"To S{j}" for j in range(hmm_obj.n_components)],
        )
        st.dataframe(df_trans, use_container_width=True)

    with col_w:
        st.markdown(f"**GMM Mixture Weights $c_{{jm}}$ (`'{sel_hmm_cmd}'`)**")
        df_weights = pd.DataFrame(
            np.round(hmm_obj.weights_, 4),
            index=[f"S{i}" for i in range(hmm_obj.n_components)],
            columns=[f"Mix {m+1}" for m in range(hmm_obj.n_mix)],
        )
        st.dataframe(df_weights, use_container_width=True)

    st.markdown("---")

    st.markdown(
        """
        #### 12. Finding the Most Likely Sequence Using Viterbi Algorithm
        - Given an unseen observation sequence $\\mathbf{O} = (\\mathbf{o}_1, \\dots, \\mathbf{o}_T)$ and model $\\lambda_w$, the **Viterbi algorithm** finds the single most probable hidden state trajectory $\\mathbf{q}^* = \\arg\\max_{\\mathbf{q}} P(\\mathbf{q}, \\mathbf{O} \\mid \\lambda_w)$ via dynamic programming:
          - **Initialization ($t=1$):** $\\delta_1(i) = \\log \\pi_i + \\log b_i(\\mathbf{o}_1)$, $\\psi_1(i) = 0$.
          - **Recursion ($2 \\le t \\le T$):** $\\delta_t(j) = \\max_{0 \\le i < N} [\\delta_{t-1}(i) + \\log a_{ij}] + \\log b_j(\\mathbf{o}_t)$, storing backpointer $\\psi_t(j) = \\arg\\max_i [\\delta_{t-1}(i) + \\log a_{ij}]$.
          - **Termination & Backtracking:** $P^* = \\max_i \\delta_T(i)$, $q_T^* = \\arg\\max_i \\delta_T(i)$, and $q_t^* = \\psi_{t+1}(q_{t+1}^*)$ for $t = T-1, \\dots, 1$.
        """
    )

    if sample_bank:
        st.markdown("##### Interactive Viterbi Most-Likely State Sequence Decoder (`predict_command()` in `train_and_evaluate.py`)")
        v_c1, v_c2 = st.columns(2)
        with v_c1:
            v_cmd = st.selectbox("Select Command Sample:", list(sample_bank.keys()), key="t3_v_cmd")
        with v_c2:
            v_file = st.selectbox(
                "Select Audio Utterance:",
                sample_bank[v_cmd],
                format_func=lambda p: os.path.basename(p),
                key="t3_v_file",
            )

        if v_file and os.path.exists(v_file):
            y_v, sr_v = load_and_trim_audio(v_file)
            feats_v, _ = extract_mfcc_features(y_v, sr_v, include_deltas=True)
            v_pred, v_scores, v_path = predict_command(models, feats_v)

            st.success(
                f"**Viterbi Decoded Command:** `{v_pred.upper()}` &nbsp;|&nbsp; "
                f"**Viterbi Normalized Log-Likelihood:** `{v_scores[v_pred]:.3f}` &nbsp;|&nbsp; "
                f"**Total Frames ($T$):** `{len(v_path)}`"
            )
            st.code(f"Most Likely Hidden State Sequence q* (t = 1..{len(v_path)}):\n{list(map(int, v_path))}", language="text")

            fig_v, ax_v = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
            t_wav = np.arange(len(y_v)) / sr_v
            t_frm = librosa.frames_to_time(np.arange(len(v_path)), sr=sr_v, hop_length=160)

            ax_v[0].plot(t_wav, y_v, color="#17365D", linewidth=0.9)
            ax_v[0].set_title(f"Speech Waveform & Viterbi State Alignment — '{v_pred.upper()}' ({os.path.basename(v_file)})")
            ax_v[0].set_ylabel("Amplitude")
            ax_v[0].grid(alpha=0.25)

            ax_v[1].step(t_frm, v_path, where="mid", color="#DC2626", linewidth=2.0)
            ax_v[1].set_yticks([0, 1, 2, 3, 4])
            ax_v[1].set_yticklabels(["State 0 (Onset)", "State 1", "State 2 (Nucleus)", "State 3", "State 4 (Coda)"])
            ax_v[1].set_xlabel("Time (s)")
            ax_v[1].set_ylabel("Hidden State q*_t")
            ax_v[1].grid(alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_v)
            plt.close(fig_v)

    st.markdown("---")

    st.markdown(
        """
        #### 13. How the HMM-GMM Model Is Trained Using Collected Speech Recordings
        Each command model $\\lambda_w$ is trained independently via **Unsupervised Baum-Welch Expectation-Maximization (EM)** in `train_and_evaluate.py` (`train_hmm_gmm_models()`):
        - **Step A — Feature Sequence Preparation:** All training recordings for command $w$ (`on`: 3,673; `off`: 3,567; `forward`: 1,478; `stop`: 3,704; `up`: 3,550; `down`: 3,733; `go`: 3,713 — **$23,418$ total training utterances** across $1,218,044$ frames) are trimmed of leading/trailing silence and converted into $39$-D MFCC observation sequences $\\{\\mathbf{O}^{(1)}, \\mathbf{O}^{(2)}, \\dots, \\mathbf{O}^{(K)}\\}$ concatenated with sequence-length boundaries (`lengths`).
        - **Step B — Parameter Initialization:** $\\boldsymbol{\\pi}$ is fixed to $[1, 0, 0, 0, 0]^\\top$, $\\mathbf{A}$ is initialized with upper-bidiagonal left-to-right probabilities ($a_{ii}=0.6, a_{i,i+1}=0.4$), and GMM means/covariances ($\\boldsymbol{\\mu}_{jm}, \\boldsymbol{\\Sigma}_{jm}$) are initialized via K-Means clustering across frames.
        - **Step C — E-Step (Forward-Backward Algorithm):** Computes scaled forward probabilities $\\alpha_t(i)$ and backward probabilities $\\beta_t(i)$ across all utterances to obtain state-mixture occupancy posteriors $\\gamma_t(j, m) = P(q_t = s_j, k_t = m \\mid \\mathbf{O}, \\lambda_w)$ and state-transition posteriors $\\xi_t(i, j) = P(q_t = s_i, q_{t+1} = s_j \\mid \\mathbf{O}, \\lambda_w)$.
        - **Step D — M-Step (Maximum Likelihood Re-Estimation):** Updates all model parameters across all $K$ training utterances until convergence ($35$ EM iterations, tolerance $10^{-2}$):
        $$\\hat{a}_{ij} = \\frac{\\sum_{k,t} \\xi_t^{(k)}(i,j)}{\\sum_{k,t,j'} \\xi_t^{(k)}(i,j')}, \\quad \\hat{c}_{jm} = \\frac{\\sum_{k,t} \\gamma_t^{(k)}(j,m)}{\\sum_{k,t,m'} \\gamma_t^{(k)}(j,m')}, \\quad \\hat{\\boldsymbol{\\mu}}_{jm} = \\frac{\\sum_{k,t} \\gamma_t^{(k)}(j,m)\\mathbf{o}_t^{(k)}}{\\sum_{k,t} \\gamma_t^{(k)}(j,m)}, \\quad \\hat{\\boldsymbol{\\Sigma}}_{jm} = \\text{diag}\\!\\left(\\frac{\\sum_{k,t} \\gamma_t^{(k)}(j,m)(\\mathbf{o}_t^{(k)}-\\hat{\\boldsymbol{\\mu}}_{jm})(\\mathbf{o}_t^{(k)}-\\hat{\\boldsymbol{\\mu}}_{jm})^\\top}{\\sum_{k,t} \\gamma_t^{(k)}(j,m)}\\right) + 0.05\\mathbf{I}$$
        """
    )

# ==============================================================================
# TAB 5: TASK 4 - RECOGNITION AND PERFORMANCE EVALUATION (ITEMS 14 - 17)
# ==============================================================================
elif current_tab == "t4":
    st.subheader("Task 4: Recognition and Performance Evaluation")

    pred_csv = os.path.join("outputs", "task4_test_predictions.csv")
    if os.path.exists(pred_csv):
        df_preds = pd.read_csv(pred_csv)
        y_true = df_preds["Reference"].astype(str)
        y_pred = df_preds["Hypothesis"].astype(str)
        total_test = len(df_preds)
        correct = int((y_true == y_pred).sum())
        substitutions = int((y_true != y_pred).sum())
        accuracy = accuracy_score(y_true, y_pred) if total_test > 0 else 0.0
        wer = (substitutions / total_test) if total_test > 0 else 0.0
        report = classification_report(
            y_true,
            y_pred,
            labels=commands,
            output_dict=True,
            zero_division=0,
        )
        macro_f1 = float(report["macro avg"]["f1-score"])
        macro_prec = float(report["macro avg"]["precision"])
        macro_rec = float(report["macro avg"]["recall"])

        train_count_map = dict(zip(df_split["Command"], df_split["Train_WAVs"]))
        total_train_files = int(df_split["Train_WAVs"].sum())

        st.markdown("#### 14 & 15. Unseen-Speaker Test Recognition & Evaluation Metrics (Accuracy & Word Error Rate)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("14. Test Utterances (N)", f"{total_test}")
        k2.metric("15a. Command Accuracy", f"{accuracy * 100:.2f}%", delta=f"{correct}/{total_test} Correct")
        k3.metric("15b. Word Error Rate (WER)", f"{wer * 100:.2f}%", delta=f"S={substitutions}, D=0, I=0", delta_color="inverse")
        k4.metric("Macro F1-Score", f"{macro_f1:.2f}")

        col_cm, col_rep = st.columns([1.15, 1])
        with col_cm:
            st.markdown("#### 16a. Confusion Matrix")
            cm_path = os.path.join("outputs", "task4_confusion_matrix.png")
            if os.path.exists(cm_path):
                st.image(cm_path, use_container_width=True)
            else:
                st.warning("Run `python train_and_evaluate.py` to generate `outputs/task4_confusion_matrix.png`.")

        with col_rep:
            st.markdown("#### 16b. Per-Command Classification Metrics")
            rows_rep = []
            for cmd_lbl in commands:
                cmd_m = report.get(cmd_lbl, {})
                rows_rep.append({
                    "Command": cmd_lbl,
                    "Train Files": int(train_count_map.get(cmd_lbl, 0)),
                    "Test Support": int(cmd_m.get("support", 0)),
                    "Precision": round(float(cmd_m.get("precision", 0.0)), 2),
                    "Recall": round(float(cmd_m.get("recall", 0.0)), 2),
                    "F1-Score": round(float(cmd_m.get("f1-score", 0.0)), 2),
                })
            rows_rep.append({
                "Command": "Macro Avg",
                "Train Files": total_train_files,
                "Test Support": total_test,
                "Precision": round(macro_prec, 2),
                "Recall": round(macro_rec, 2),
                "F1-Score": round(macro_f1, 2),
            })
            report_df = pd.DataFrame(rows_rep)
            st.dataframe(report_df, use_container_width=True, hide_index=True)

            best_cmd = max(commands, key=lambda c: report.get(c, {}).get("f1-score", 0.0))
            lowest_cmd = min(commands, key=lambda c: report.get(c, {}).get("f1-score", 0.0))
            st.info(
                f"""
                **17. Discussion of Speaker Variations, Misclassifications & Limitations:**
                - **Measured Evaluation Summary:** Across **{total_test}** test utterances, the model achieved **{accuracy * 100:.2f}%** accuracy (**{correct}/{total_test}** correct), **{wer * 100:.2f}%** WER (**{substitutions}** substitutions), and a **{macro_f1:.2f}** macro F1-score.
                - **Command Comparison:** Highest F1-score was observed on **`{best_cmd}`** ({report.get(best_cmd, {}).get('f1-score', 0.0):.2f}), while **`{lowest_cmd}`** ({report.get(lowest_cmd, {}).get('f1-score', 0.0):.2f}) showed greater sensitivity to speaker pitch, articulation speed, or phonetic similarity.
                - **System Limitation:** Closed-set Viterbi decoding selects the highest-scoring command from the 7-word vocabulary without an out-of-vocabulary (OOV) rejection threshold.
                """
            )

        st.markdown("#### 14 & 16c. Utterance-Level Test Predictions & Viterbi State Paths")
        st.dataframe(df_preds, use_container_width=True, hide_index=True)
    else:
        st.warning("`outputs/task4_test_predictions.csv` not found. Run `python train_and_evaluate.py` to generate evaluation results.")

# ==============================================================================
# TAB 6: MODEL, DATA & OUTPUTS (ML ARCHITECTURE, DATASET & ARTIFACTS)
# ==============================================================================
elif current_tab == "overview":
    st.subheader("Model Architecture, Dataset Splits & Generated Outputs")

    if st.button("🔄 Refresh Disk Counts & Cache", key="refresh_overview_btn"):
        st.cache_resource.clear()
        st.rerun()

    st.markdown("#### 1. Machine Learning Algorithms & Statistical Modelling Used")
    st.markdown(
        """
        This project uses **generative probabilistic sequence modelling** (classical statistical speech recognition, rather than deep neural networks or end-to-end transformers) combining DSP feature engineering with hidden Markov and Gaussian mixture models:
        - **Feature Representation (39-D MFCCs):** $13$ static Mel-Frequency Cepstral Coefficients ($c_0\\text{–}c_{12}$) via Type-II DCT over $26$ Mel filterbanks + $13$ first-order Delta ($\\Delta$) + $13$ second-order Double-Delta ($\\Delta\\Delta$) with utterance-level Cepstral Mean Normalization (CMN).
        - **Acoustic Sequence Model (7 × Left-to-Right Bakis HMMs):** One independent **$5$-state** (`n_components=5`) Left-to-Right continuous-density HMM per command (`on`, `off`, `forward`, `stop`, `up`, `down`, `go`), enforcing forward progression ($a_{ii}=0.6$, $a_{i,i+1}=0.4$, absorbing final state).
        - **State Emission Density (4-Component Diagonal GMM):** Each hidden state models continuous $39$-D observation emissions using **$4$ diagonal-covariance Gaussian mixtures** (`n_mix=4`, `covariance_type="diag"`, `min_covar=0.05` floor) initialized via K-Means.
        - **Training Algorithm (Baum-Welch Expectation-Maximization):** Unsupervised EM (`n_iter=35`, `tol=1e-2`) via forward-backward posteriors to re-estimate transition probabilities ($A$), mixture weights ($c_{jm}$), means ($\\boldsymbol{\\mu}_{jm}$), and diagonal covariances ($\\boldsymbol{\\Sigma}_{jm}$).
        - **Inference & Decoding Algorithm (Viterbi Dynamic Programming):** Finds the optimal hidden state sequence $\\mathbf{q}^*$ and frame-normalized Viterbi log-likelihood score for each of the $7$ command models, selecting $\\arg\\max_w \\frac{1}{T}\\log P(\\mathbf{q}^*, \\mathbf{O} \\mid \\lambda_w)$.
        """
    )

    st.markdown("#### 2. Training Data vs. Test Data Split")
    tot_tr = int(df_split["Train_WAVs"].sum())
    tot_te = int(df_split["Test_WAVs"].sum())
    tot_ov = int(df_split["Overlap_Speakers"].sum())

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Training WAVs", f"{tot_tr:,}")
    d2.metric("Total Test WAVs", f"{tot_te:,}")
    d3.metric("Overlapping Speakers", f"{tot_ov}")
    d4.metric("Trained HMM-GMM Models", f"{len(models)} classes")

    st.dataframe(df_split, use_container_width=True, hide_index=True)

    fig_split, ax_split = plt.subplots(figsize=(9, 3.2))
    x_idx = np.arange(len(df_split))
    ax_split.bar(x_idx, df_split["Train_WAVs"], color="#17365D", width=0.55)
    ax_split.set_xticks(x_idx)
    ax_split.set_xticklabels(df_split["Command"])
    ax_split.set_ylabel("Training WAV Count")
    ax_split.set_title("Training Utterances per Command")
    ax_split.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig_split)
    plt.close(fig_split)

    st.markdown("---")

    st.markdown("#### 3. Serialized Model Bundle & Generated Output Artifacts")
    artifacts = [
        ("models/hmm_gmm_models.pkl", "Serialized dict containing all 7 trained `GMMHMM` models, `commands`, `n_states=5`, and `n_mix=4`."),
        ("outputs/task1_acoustic_summary.csv", "Corpus-wide mean Peak Amplitude, Duration, Pitch F0, RMS Energy, and ZCR per command."),
        ("outputs/task1_task2_signal_and_mfcc_analysis.png", "4-panel waveform, voiced/unvoiced RMS/ZCR, STFT spectrogram, and 13-MFCC diagnostic figure."),
        ("outputs/task4_test_predictions.csv", "Utterance-level test predictions, correctness flags, normalized Viterbi scores, and visited states."),
        ("outputs/task4_confusion_matrix.png", "7×7 confusion matrix heatmap."),
    ]
    art_df = pd.DataFrame([
        {
            "Artifact Path": f"`{path}`",
            "Status": "Present" if os.path.exists(path) else "Missing (Run train_and_evaluate.py)",
            "Size (KB)": round(os.path.getsize(path) / 1024, 1) if os.path.exists(path) else 0.0,
            "Role in Pipeline": desc,
        }
        for path, desc in artifacts
    ])
    st.dataframe(art_df, use_container_width=True, hide_index=True)

    pred_csv_ov = os.path.join("outputs", "task4_test_predictions.csv")
    if os.path.exists(pred_csv_ov):
        st.markdown("#### 4. Live Output Explorer: Per-Command Test Performance & Misclassified Utterances")
        df_p = pd.read_csv(pred_csv_ov)
        per_cmd_acc = (
            df_p.groupby("Reference")["Correct"]
            .agg(Total="count", Correct="sum", Accuracy_Pct=lambda s: round(100.0 * s.mean(), 1))
            .reset_index()
            .rename(columns={"Reference": "Command", "Accuracy_Pct": "Accuracy (%)"})
        )

        col_out_tbl, col_out_err = st.columns([1, 1.25])
        with col_out_tbl:
            st.markdown("**Per-Command Accuracy on Test Utterances**")
            st.dataframe(per_cmd_acc, use_container_width=True, hide_index=True)

        with col_out_err:
            st.markdown("**Misclassified Test Utterances (Substitutions)**")
            df_err = df_p[~df_p["Correct"]]
            if len(df_err) == 0:
                st.success("Zero misclassifications across all test utterances!")
            else:
                st.dataframe(df_err, use_container_width=True, hide_index=True)

    fig_diag, ax_diag = plt.subplots(1, 2, figsize=(11, 3.6))
    sig_png = os.path.join("outputs", "task1_task2_signal_and_mfcc_analysis.png")
    cm_png = os.path.join("outputs", "task4_confusion_matrix.png")
    if os.path.exists(sig_png):
        ax_diag[0].imshow(plt.imread(sig_png))
        ax_diag[0].set_title("Task 1 & 2 Diagnostic Plot")
    else:
        ax_diag[0].text(0.5, 0.5, "task1_task2_signal_and_mfcc_analysis.png not found", ha="center", va="center")
    ax_diag[0].axis("off")

    if os.path.exists(cm_png):
        ax_diag[1].imshow(plt.imread(cm_png))
        ax_diag[1].set_title("Task 4 Confusion Matrix")
    else:
        ax_diag[1].text(0.5, 0.5, "task4_confusion_matrix.png not found", ha="center", va="center")
    ax_diag[1].axis("off")

    plt.tight_layout()
    st.pyplot(fig_diag)
    plt.close(fig_diag)