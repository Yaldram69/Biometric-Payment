#!/usr/bin/env python3
import os
import pickle
import numpy as np
import sounddevice as sd
import tempfile
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav

TEMPLATE_FILE = "user_templates.pkl"
NUM_SAMPLES   = 5
DURATION      = 2       # seconds per sample
FS            = 16000   # sample rate

def load_templates():
    if os.path.exists(TEMPLATE_FILE):
        with open(TEMPLATE_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_templates(templates):
    with open(TEMPLATE_FILE, "wb") as f:
        pickle.dump(templates, f)

def capture_voice_embedding(encoder):
    embs = []
    for i in range(NUM_SAMPLES):
        input(f"Press Enter to record voice sample #{i+1}/{NUM_SAMPLES}…")
        rec = sd.rec(int(DURATION * FS), samplerate=FS, channels=1)
        sd.wait()
        # write to temp WAV so preprocess_wav works reliably
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            sf.write(tf.name, rec.flatten(), FS, subtype="PCM_16")
            wav = preprocess_wav(tf.name)
        os.remove(tf.name)
        emb = encoder.embed_utterance(wav)
        embs.append(emb)
        print(f"  → Captured sample {len(embs)}/{NUM_SAMPLES}")
    return np.mean(embs, axis=0) if embs else None

def main():
    templates = load_templates()
    name = input("Enter new user name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    encoder = VoiceEncoder()
    voice_emb = capture_voice_embedding(encoder)
    if voice_emb is None:
        print("Failed to capture any voice embeddings.")
        return

    # Merge into the big dict
    user_entry = templates.get(name, {})
    user_entry["voice"] = voice_emb
    templates[name] = user_entry
    save_templates(templates)

    print(f"✅ Saved voice embedding for user '{name}'.")
    print(f"Current users: {list(templates.keys())}")

if __name__ == "__main__":
    main()