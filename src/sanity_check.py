import os

# Define the dataset path relative to your project root
RAW_DATA_PATH = os.path.join("data", "raw")

EMOTIONS = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

def verify_dataset():
    if not os.path.exists(RAW_DATA_PATH):
        print(f"[ERROR] Could not find the raw data folder at: {RAW_DATA_PATH}")
        print("Please ensure your folders are structured correctly.")
        return

    total_files = 0
    emotion_counts = {emotion: 0 for emotion in EMOTIONS.values()}
    
    # Loop through the directory structure
    for root, dirs, files in os.walk(RAW_DATA_PATH):
        for file in files:
            if file.endswith(".wav"):
                total_files += 1
                parts = file.split("-")
                
                # Verify it matches the RAVDESS format length
                if len(parts) >= 3:
                    emotion_idx = parts[2]
                    if emotion_idx in EMOTIONS:
                        emotion_name = EMOTIONS[emotion_idx]
                        emotion_counts[emotion_name] += 1

    print("--- DATASET SANITY CHECK COMPLETE ---")
    print(f"Total .wav audio files found: {total_files}")
    print("\nParsed Class Breakdown:")
    for emotion, count in emotion_counts.items():
        print(f" - {emotion.capitalize()}: {count} samples")

if __name__ == "__main__":
    verify_dataset()