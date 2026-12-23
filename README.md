# Mind Diary: On-Device Speech Emotion Recognition on Arduino UNO Q

Mind Diary is a voice journaling service that recognizes the emotion of spoken diary entries entirely on a single Arduino UNO Q board.
This project was developed as part of the **26-2 Capstone Design course at Kyung Hee University**.

## Project goal

The ultimate goal of this project is **On-Device Speech Emotion Recognition (SER)**: recognizing emotion from Korean speech in real time on a small, low-power board, without sending any audio or text to the cloud.

The voice diary is the application we built to test that goal in everyday use. A user talks about their day, and the board listens to both *how* they speak (voice) and *what* they say (transcribed text), decides the emotion of each segment, and saves it as a diary entry. Transcription, emotion recognition and personalization all run on the board.

- Target emotions (7): neutral, happy, sad, angry, surprised, disgust, fearful
- Hardware: Arduino UNO Q (Cortex-A53 quad-core CPU, no NPU) + ReSpeaker XVF3800 USB microphone
- No cloud calls at any stage

## Results

Evaluated on a speaker-independent Korean test set (1,019 utterances).

| Configuration | Accuracy | Macro-F1 |
|---|---|---|
| wav2vec2-base, voice only (starting point) | 0.447 | 0.457 |
| WavLM Base+, voice only (Korean data only, L_full) | 0.516 | 0.526 |
| WavLM Base+, voice only (final model, + 4th-year data and RAVDESS) | 0.527 | 0.522 |
| Text only (SenseVoice transcripts + TF-IDF) | 0.608 | 0.634 |
| **Voice + text fusion, final model, FP32** | 0.668 | **0.683** |
| **Voice + text fusion, final model, ONNX int8 (board configuration)** | 0.658 | **0.674** |

Fusion weights in this table were chosen on the validation set (voice weight 0.3 for the final model). The board app later applies voice calibration and a 0.5 : 0.5 weighting (see stage 6 below).

| Board measurement ¹ | Result |
|---|---|
| Board vs. Colab prediction agreement | 98.2% |
| Latency per segment on the board | 4.03 s |
| Memory use on the board | 761 MB |

¹ Measured on the UNO Q with the previous WavLM build (L_full). The final model has the same architecture and file size.

## Model training and compression

### Voice emotion model (WavLM Base+)

| Item | Details |
|---|---|
| Base model | [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus), self-supervised, pretrained on about 94k hours of speech (Libri-Light, GigaSpeech, VoxPopuli) |
| Fine-tuning task | Utterance-level emotion classification (`AutoModelForAudioClassification`), starting from the pretrained checkpoint `microsoft/wavlm-base-plus` with a new classification head |
| Training data | [AI Hub: Conversational Speech Dataset for Emotion Classification (감정 분류를 위한 대화 음성 데이터셋)](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=120&topMenu=100&aihubDataSe=extrldata&dataSetSn=263): 5th-year and 5th-year 2nd-round releases (all training-speaker utterances), plus 4th-year utterances and RAVDESS (1,440 English utterances) added to the training set only. 4th-year speakers who may overlap with validation/test speakers (matched by approximate birth year and gender) were excluded |
| Labels | 7 emotions, using utterances where at least 3 of 5 annotators agreed (majority vote, ties dropped). The head keeps the 8-class RAVDESS label space; RAVDESS *calm* utterances are trained as *neutral*, and the *calm* probability is added to *neutral* at inference |
| Input | 16 kHz mono, truncated or zero-padded to 4 s (64,000 samples), no waveform normalization. On the board, longer segments are split into 4 s windows and averaged (up to 2 windows) |
| Split and metric | AI Hub has no speaker IDs, so age + gender groups were used as speakers for a speaker-independent split (about 70 / 15 / 15% train / validation / test). Validation and test are capped at 150 utterances per emotion (1,019 test utterances). Metric: macro-F1 |
| Training environment | Google Colab, NVIDIA T4 GPU, PyTorch + Hugging Face Transformers `Trainer` |
| Hyperparameters | Learning rate 3e-5, batch size 16, 5 epochs for the final model (10 epochs on the 1,000-per-emotion subset, 6 with all 5th-year data), 100 warmup steps, mixed precision (fp16), default AdamW with linear decay |
| Training details | CNN feature encoder frozen (`freeze_feature_encoder`); class-weighted cross-entropy (inverse class frequency); best epoch selected by validation macro-F1; the test set is used only once at the end |

### Compression for the board

PyTorch and Transformers are too heavy for the UNO Q, and PyTorch dynamic int8 quantization did not work for WavLM. The fine-tuned model was therefore converted as follows:

1. **Export to ONNX** so the board needs only ONNX Runtime (shared with the SenseVoice runtime), not PyTorch.
2. **Dynamic int8 quantization of MatMul only, per channel** (`quantize_dynamic(..., weight_type=QInt8, op_types_to_quantize=['MatMul'], per_channel=True)`, ONNX opset 14). The transformer matrix multiplications hold most of the compute, so only they were quantized; attention score computation stays in FP32.
3. **Keep the convolutional feature encoder in FP32.** It reads the raw waveform, has a wide value range and is sensitive to quantization error.
4. **Rewrite preprocessing in numpy** so it matches the training pipeline without PyTorch.

Why only MatMul: quantizing all operators (including Conv) destroyed accuracy in our wav2vec2-base test (RAVDESS 4 emotions, Colab CPU, 4 s input).

| Quantization | Size (MB) | Latency (s) | Accuracy |
|---|---|---|---|
| ONNX FP32 | 379 | 1.14 | 74.2% |
| ONNX int8, all operators | 95 | 1.05 | 50.8% |
| ONNX int8, all operators, per channel | 96 | 1.21 | 30.0% |
| **ONNX int8, MatMul only** | 122 | **0.64** | **75.8%** |

For WavLM, per-tensor int8 lowered fused macro-F1 from 0.669 to 0.647 on the earlier L_full build, so five quantization variants were compared (all MatMul / feed-forward only / per-tensor vs. per-channel / first and last layers kept in FP32). Per-channel quantization of all MatMul layers (`all_pc`) kept the same size and latency with a smaller loss and was adopted for the final model. With it, the final model's fused macro-F1 goes from 0.683 (FP32) to 0.674 (int8). The int8 file is about 123 MB, about one third of the FP32 ONNX file (about 380 MB). The numpy preprocessing was checked to match the Hugging Face feature extractor.

### Text emotion model and fusion

- **Speech-to-text:** [SenseVoice](https://github.com/FunAudioLLM/SenseVoice), used as released (int8 ONNX from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases)), no fine-tuning.
- **Text classifier:** character n-gram TF-IDF (`analyzer='char_wb'`, `ngram_range=(2, 4)`, `min_df=2`, `sublinear_tf=True`) + logistic regression (`C=4`, `class_weight='balanced'`), trained on about 16,000 AI Hub transcripts from the training speaker groups. Character n-grams handle Korean particles and endings attached to words. The file is a few MB and classifies in milliseconds.
- **Fusion:** weighted average of voice and text probabilities. Dataset offsets for the voice probabilities were chosen on the validation set together with the fusion weight, giving the final 0.5 : 0.5 weighting.

## How it works

```
XVF3800 mic (2 channels)
   │
   ├─ segmentation: a 0.8 s pause ends a segment; segments longer than 12 s are cut at the quietest point
   │
   ├─ ch1 (ASR-processed) ──> SenseVoice (speech-to-text, int8) ──> TF-IDF classifier ──> 7 text emotion probabilities
   │
   └─ ch0 (intonation kept) ─> WavLM Base+ fine-tuned (ONNX, MatMul int8) ──> 7 voice emotion probabilities
                                    └─> voice calibration (dataset offsets + 7-sentence personal offsets)
   │
   └─ fusion: 0.5 : 0.5 weighted average + voice-override rule
              (replaced by the on-board personal classifier once enough confirmed labels exist)
   │
   └─ result ──> LED matrix icon on the board, journal log, web dashboard
```

## Development journey

The project went through seven stages. Stages 1–4 were driven by test-set results; stages 5–7 solved problems that appeared only with real users and a real microphone.

| Stage | Problem | Solution |
|---|---|---|
| 1. Voice model selection | wav2vec2-base stayed at 0.457 even with 16× more data | Switched the backbone to WavLM Base+ and fine-tuned it for emotion classification (macro-F1 0.457 → 0.526) |
| 2. Voice + text fusion | Voice alone stayed below the 0.65 target | Added SenseVoice transcription + TF-IDF text emotion, fused with the voice model |
| 3. Board deployment | PyTorch is too heavy for the board; full int8 quantization destroyed accuracy | Exported to ONNX and quantized only MatMul to per-channel int8, keeping the Conv front end in FP32; rewrote preprocessing in numpy |
| 4. Real-time journaling | A diary needs continuous listening, not single utterances | Three threads (mic → segmentation → classification), per-segment decisions, and a per-record emotion summary |
| 5. Neutral bias in real use | Almost every real segment was classified as neutral | Voice-override rule (follow the voice when it is ≥ 0.5 confident and the text is neutral) and a fix to loudness scaling |
| 6. Personal calibration | Training data is acted speech; real users speak in their everyday tone | Two layers of offsets added to voice log probabilities: dataset offsets from the validation set, and personal offsets fitted from 7 emotion sentences read at first use |
| 7. Personal classifier | One-time calibration cannot use the diary entries that accumulate | A small logistic-regression classifier (105 parameters) trained on the board from segments the user confirmed or corrected; replaced only when it beats the current rule on the latest 20% of labels |

## Repository structure

```
board/       Arduino App Lab app for UNO Q
  python/      main.py, journal_mode.py, ser_pipeline.py, mic_input.py,
               profile_mode.py, personal_model.py, calib_mode.py, web_bridge.py
  sketch/      LED matrix sketch for the MCU
dashboard/   Flask web dashboard (runs on a laptop on the same network)
notebooks/   Colab notebooks for training, ONNX conversion and evaluation
docs/        Final presentation and report
```

## Getting started

### 1. Prepare the models (not included in this repository)

Model files are not included because of their size and licenses. Place them under `board/python/models/`.

| File | Source |
|---|---|
| `ser_w.int8.onnx` | Fine-tuned from [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus) ([paper](https://arxiv.org/abs/2110.13900)), then exported to ONNX and quantized with the notebooks in `notebooks/` |
| `text_tfidf.joblib` | Trained with the notebooks in `notebooks/` |
| `sensevoice/model.int8.onnx`, `sensevoice/tokens.txt` | [SenseVoice](https://github.com/FunAudioLLM/SenseVoice), int8 ONNX build from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases) |

Training uses the Korean [Conversational Speech Dataset for Emotion Classification (감정 분류를 위한 대화 음성 데이터셋)](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=120&topMenu=100&aihubDataSe=extrldata&dataSetSn=263) from AI Hub (4th-year, 5th-year and 5th-year 2nd-round releases). The data must be requested directly from AI Hub and is not included here. [RAVDESS](https://zenodo.org/records/1188976) was added to the training set only.

### 2. Run the dashboard (laptop)

```
cd dashboard
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in a browser and allow TCP port 5000 through the firewall.

### 3. Run the board app (Arduino UNO Q)

1. Create a new app in Arduino App Lab and copy the contents of `board/` into the app folder.
2. In `board/python/web_bridge.py`, set `URL` to the IP address of the laptop running the dashboard.
3. In `board/python/main.py`, check `WEB_DASHBOARD=True`, `PERSONAL_MODEL=True` and `PROFILE_TYPE='emotion'`.
4. Run the app from App Lab. On first use, the user reads 7 emotion sentences to register their voice.

## Notes

- **Data and privacy:** AI Hub data, models trained on it, recordings, diary logs and personal calibration files are not distributed in this repository.
- **Character images:** The cat character images are not included. The dashboard shows a placeholder (a colored circle with an emotion symbol) instead. Put the images in `dashboard/static/images/` to show the cat again.
- **Licenses:** SenseVoice follows the FunASR model license. RAVDESS is licensed under CC BY-NC-SA 4.0. Code license: (to be decided by the team).

## Data

This project uses the [Conversational Speech Dataset for Emotion Classification (감정 분류를 위한 대화 음성 데이터셋)](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=120&topMenu=100&aihubDataSe=extrldata&dataSetSn=263) provided by AI Hub (aihub.or.kr), operated by the National Information Society Agency (NIA) of Korea, and the [RAVDESS](https://zenodo.org/records/1188976) dataset (Livingstone & Russo, 2018).

## Team

유현우, 전영채, 백수진 — Kyung Hee University, Capstone Design
