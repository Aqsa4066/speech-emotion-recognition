import os
import librosa
import soundfile as sf
import numpy as np

# Dataset configuration
RAW_DATA_PATH = os.path.join("data", "raw")
PROCESSED_DATA_PATH = os.path.join("data", "processed")

EMOTIONS = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

def extract_spectral_properties(file_path):
    """
    Parses a single audio clip to evaluate complex spectral frequencies.
    Flattens time dimensions by taking the mean across frames.
    """
    try:
        with sf.SoundFile(file_path) as audio_file:
            X = audio_file.read(dtype="float32")
            sample_rate = audio_file.samplerate
            
            # Guard against corrupted or completely empty audio tracks
            if len(X) == 0:
                return None
                
            # 1. Compute Short-Time Fourier Transform (STFT) absolute magnitude
            stft = np.abs(librosa.stft(X))
            
            # 2. Feature 1: Mel-Frequency Cepstral Coefficients (MFCCs - 40 tracks)
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            
            # 3. Feature 2: Chroma STFT (Tracks the 12 semitone pitch classes)
            chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            
            # 4. Feature 3: Mel Spectrogram (Tracks energy frequency bands over time)
            mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            
            # Combine all features horizontally into a single 1D numpy array
            # Total features = 40 (MFCC) + 12 (Chroma) + 128 (Mel default) = 180 values
            return np.hstack((mfccs, chroma, mel))
            
    except Exception as e:
        print(f"[WARNING] Skipping file {file_path} due to reading error: {e}")
        return None

def main():
    features = []
    labels = []
    processed_count = 0

    print("Starting Feature Extraction... This will take a few minutes for 2,880 files.")
    
    # Traverse through all subfolders
    for root, dirs, files in os.walk(RAW_DATA_PATH):
        for file in files:
            if file.endswith('.wav'):
                parts = file.split('-')
                if len(parts) >= 3:
                    emotion_idx = parts[2]
                    
                    if emotion_idx in EMOTIONS:
                        file_path = os.path.join(root, file)
                        vector = extract_spectral_properties(file_path)
                        
                        if vector is not None:
                            features.append(vector)
                            labels.append(EMOTIONS[emotion_idx])
                            processed_count += 1
                            
                            # Print a progress marker every 200 files processed
                            if processed_count % 200 == 0:
                                print(f"Processed {processed_count}/2880 files...")

    # Convert native Python lists into high-performance NumPy arrays
    X = np.array(features)
    y = np.array(labels)
    
    # Ensure the target directory exists and save arrays to disk
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
    np.save(os.path.join(PROCESSED_DATA_PATH, "X_features.npy"), X)
    np.save(os.path.join(PROCESSED_DATA_PATH, "y_labels.npy"), y)
    
    print("\n--- PHASE 3 COMPLETE ---")
    print(f"Successfully processed and saved features for {X.shape[0]} samples.")
    print(f"Features Array Shape (Samples, Extracted Features): {X.shape}")
    print(f"Labels Array Shape: {y.shape}")

if __name__ == "__main__":
    main()