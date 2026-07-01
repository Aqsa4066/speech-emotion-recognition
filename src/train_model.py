import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

PROCESSED_DATA_PATH = os.path.join("data", "processed")
SAVED_MODELS_PATH = os.path.join("saved_models")

def train_pipeline():
    print("Loading preprocessed audio feature matrices...")
    X = np.load(os.path.join(PROCESSED_DATA_PATH, "X_features.npy"))
    y_strings = np.load(os.path.join(PROCESSED_DATA_PATH, "y_labels.npy"))
    
    # FIX: Encode text strings ('happy', 'sad') into integers (0, 1, 2...)
    # This prevents scikit-learn from crashing during early_stopping internal scoring
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_strings)
    print(f"Encoded string classes into numeric targets. Classes: {list(label_encoder.classes_)}")

    # Split into Training & Testing Sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Standardize Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize the Multi-Layer Perceptron
    print("\nInitializing Multi-Layer Perceptron Architecture...")
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        batch_size=32,
        max_iter=500,
        early_stopping=True,      # This will now work flawlessly with numbers!
        validation_fraction=0.1,
        verbose=True,
        random_state=42
    )

    # Execute Training Loop
    print("Training started...")
    mlp_model.fit(X_train_scaled, y_train)

    # Evaluate Network Performance
    print("\nEvaluating model performance...")
    predictions = mlp_model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, predictions)
    print("\n" + "="*50)
    print(f"FINAL EVALUATION TEST ACCURACY: {accuracy * 100:.2f}%")
    print("="*50)
    
    # Map numbers back to original string representations for a beautiful final printout
    print("\nDetailed Multi-Class Classification Performance Report:\n")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_))

    # Persist everything including our encoder schema
    os.makedirs(SAVED_MODELS_PATH, exist_ok=True)
    
    with open(os.path.join(SAVED_MODELS_PATH, "emotion_mlp_model.pkl"), "wb") as f:
        pickle.dump(mlp_model, f)
    with open(os.path.join(SAVED_MODELS_PATH, "audio_scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(SAVED_MODELS_PATH, "label_encoder.pkl"), "wb") as f:
        pickle.dump(label_encoder, f)
        
    print("\nModel weights, feature scaler, and label encoder saved securely!")

if __name__ == "__main__":
    train_pipeline()