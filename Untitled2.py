
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import requests
import re
import os

# ============================================
# STEP 1: DATASET LOADING
# ============================================
print("Downloading Shakespeare dataset...")
url = "https://www.gutenberg.org/files/100/100-0.txt"
response = requests.get(url)
text = response.text

# Take first 200000 characters to save training time
text = text[:200000]
print(f"Dataset loaded! Total characters: {len(text)}")

# ============================================
# STEP 2: PREPROCESSING
# ============================================
print("Preprocessing text...")

# Convert to lowercase
text = text.lower()

# Remove punctuation and special characters
text = re.sub(r'[^a-z\s]', '', text)

# Remove extra spaces
text = re.sub(r'\s+', ' ', text).strip()

print(f"Cleaned text length: {len(text)}")

# Create character mappings
chars = sorted(list(set(text)))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}

vocab_size = len(chars)
print(f"Vocabulary size: {vocab_size}")

# ============================================
# STEP 3: PREPARE INPUT-OUTPUT PAIRS
# ============================================
print("Preparing sequences...")

SEQ_LENGTH = 50  # Input sequence length
STEP = 3         # Step size

sequences = []
next_chars = []

for i in range(0, len(text) - SEQ_LENGTH, STEP):
    sequences.append(text[i:i + SEQ_LENGTH])
    next_chars.append(text[i + SEQ_LENGTH])

print(f"Total sequences: {len(sequences)}")

# Convert to numpy arrays
X = np.zeros((len(sequences), SEQ_LENGTH, vocab_size), dtype=np.bool_)
y = np.zeros((len(sequences), vocab_size), dtype=np.bool_)

for i, seq in enumerate(sequences):
    for t, char in enumerate(seq):
        X[i, t, char_to_idx[char]] = 1
    y[i, char_to_idx[next_chars[i]]] = 1

print("Data preparation complete!")

# Split into train and validation
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

# ============================================
# STEP 4: MODEL DESIGN
# ============================================
print("Building LSTM model...")

model = Sequential([
    LSTM(128, input_shape=(SEQ_LENGTH, vocab_size), return_sequences=True),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# ============================================
# STEP 5: MODEL TRAINING
# ============================================
print("Training model...")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=128,
    epochs=10,
    callbacks=callbacks
)

print("Training complete!")

# ============================================
# STEP 6: TEXT GENERATION
# ============================================
def generate_text(seed_text, length=200, temperature=1.0):
    """
    Generate text based on seed input
    temperature: controls randomness (lower = more predictable)
    """
    generated = seed_text
    current_seq = seed_text.lower()
    current_seq = re.sub(r'[^a-z\s]', '', current_seq)

    # Pad or trim to SEQ_LENGTH
    if len(current_seq) < SEQ_LENGTH:
        current_seq = current_seq.rjust(SEQ_LENGTH)
    else:
        current_seq = current_seq[-SEQ_LENGTH:]

    for _ in range(length):
        # Prepare input
        x_pred = np.zeros((1, SEQ_LENGTH, vocab_size))
        for t, char in enumerate(current_seq):
            if char in char_to_idx:
                x_pred[0, t, char_to_idx[char]] = 1

        # Predict next character
        preds = model.predict(x_pred, verbose=0)[0]

        # Apply temperature
        preds = np.log(preds + 1e-10) / temperature
        preds = np.exp(preds)
        preds = preds / np.sum(preds)

        next_idx = np.random.choice(len(chars), p=preds)
        next_char = idx_to_char[next_idx]

        generated += next_char
        current_seq = current_seq[1:] + next_char

    return generated

# ============================================
# STEP 7: GENERATE SAMPLE OUTPUTS
# ============================================
print("\n" + "="*50)
print("GENERATED TEXT SAMPLES")
print("="*50)

seeds = [
    "to be or not to be",
    "the king of england",
    "love is blind and"
]

for seed in seeds:
    print(f"\nSeed: '{seed}'")
    print("-" * 40)
    
    # Low temperature - more predictable
    print("Temperature 0.5 (predictable):")
    print(generate_text(seed, length=150, temperature=0.5))
    
    # High temperature - more creative
    print("\nTemperature 1.0 (creative):")
    print(generate_text(seed, length=150, temperature=1.0))
    print("="*50)

print("\nTask Complete! Upload this file to GitHub.")