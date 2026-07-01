# Speech Emotion Recognition Pipeline & REST API

An end-to-end Signal Processing and Machine Learning system that extracts complex spectral frequency profiles from real human voice clips to predict underlying emotional baselines. 

## 🚀 Features & Architecture
- **Digital Signal Processing (DSP):** Utilizes `librosa` and `soundfile` to extract 180 low-dimensional statistical feature vectors (40 MFCCs, 12 Chroma STFT classes, and 128 Mel Spectrogram frequency bands).
- **Neural Network Classification:** Trains a Multi-Layer Perceptron (MLP) Artificial Neural Network engineered with feature standardization scaling and validation early-stopping.
- **Production API Layer:** High-performance asynchronous `FastAPI` service that consumes raw audio streams in-memory for instant, low-latency multi-class probability inference.

---

## 📈 Model Performance Metrics
The system evaluates voice tracks across 8 distinct emotional states (*neutral, calm, happy, sad, angry, fearful, disgust, surprised*).

- **Final Evaluation Test Accuracy:** **90.59%**

### Classification Performance Report
```text
              precision    recall  f1-score   support
       angry       0.92      0.95      0.94        77
        calm       0.90      0.93      0.92        76
     disgust       0.92      0.88      0.90        77
     fearful       0.87      0.89      0.88        76
       happy       0.88      0.86      0.87        76
     neutral       0.85      1.00      0.92        39
         sad       0.95      0.92      0.93        77
   surprised       0.94      0.86      0.90        76