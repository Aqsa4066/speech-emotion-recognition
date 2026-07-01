import io
import os
import pickle
import numpy as np
import librosa
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Speech Emotion Recognition Engine",
    description="Production-ready REST API evaluating spectral audio properties to predict underlying emotional baselines."
)

# Define paths to saved model components
SAVED_MODELS_PATH = os.path.join("saved_models")
MODEL_PATH = os.path.join(SAVED_MODELS_PATH, "emotion_mlp_model.pkl")
SCALER_PATH = os.path.join(SAVED_MODELS_PATH, "audio_scaler.pkl")
ENCODER_PATH = os.path.join(SAVED_MODELS_PATH, "label_encoder.pkl")

# Safety check: Ensure model binaries exist before starting the server
if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(ENCODER_PATH)):
    raise RuntimeError("Critical model artifacts missing! Please complete Phase 4 training first.")

# Load the trained assets into memory once on startup for maximum speed
print("Loading model artifacts into production memory context...")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)
with open(ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)
print("All artifacts successfully loaded. Model engine ready.")

def pipeline_inference(audio_bytes):
    """
    Takes in-memory audio bytes, processes them using the exact same 
    DSP logic as training, and outputs a clean feature matrix.
    """
    with io.BytesIO(audio_bytes) as bio:
        with sf.SoundFile(bio) as audio_file:
            X = audio_file.read(dtype="float32")
            sample_rate = audio_file.samplerate
            
            if len(X) == 0:
                raise ValueError("The provided audio file contains an empty data payload.")
            
            # Execute exact same feature extraction steps
            stft = np.abs(librosa.stft(X))
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            
            # Combine into a single 1D vector and reshape to (1, 180) for single-sample inference
            feature_vector = np.hstack((mfccs, chroma, mel)).reshape(1, -1)
            return feature_vector

# Schema for the JSON API output response
class EmotionResponse(BaseModel):
    predicted_emotion: str
    confidence_scores: dict

@app.get("/")
def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict-emotion/", response_model=EmotionResponse)
async def predict_emotion(file: UploadFile = File(...)):
    # Validate payload extension profiles
    if not file.filename.lower().endswith(('.wav', '.mp3', '.ogg', '.flac')):
        raise HTTPException(status_code=400, detail="Unsupported audio file format extension.")
        
    try:
        # Read file directly into an in-memory byte buffer (super fast, no disk thrashing)
        audio_data = await file.read()
        
        # 1. Transform raw bytes into spectral numerical features
        features = pipeline_inference(audio_data)
        
        # 2. Transform features using our calibrated training scale
        scaled_features = scaler.transform(features)
        
        # 3. Generate predictions
        numeric_prediction = model.predict(scaled_features)[0]
        probabilities = model.predict_proba(scaled_features)[0]
        
        # 4. Decode the numeric classification index back into its actual emotion text
        string_prediction = label_encoder.inverse_transform([numeric_prediction])[0]
        
        # Map out full probability distributions across all available classes
        confidence_map = {
            label_encoder.classes_[i]: round(float(probabilities[i] * 100), 2)
            for i in range(len(label_encoder.classes_))
        }
        
        return EmotionResponse(
            predicted_emotion=string_prediction.upper(),
            confidence_scores=confidence_map
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference pipeline execution failure: {str(e)}")