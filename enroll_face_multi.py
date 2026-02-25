#!/usr/bin/env python3
import os
import pickle
import numpy as np
import cv2
import face_recognition

TEMPLATE_FILE = "user_templates.pkl"
NUM_SAMPLES = 5

def load_templates():
    if os.path.exists(TEMPLATE_FILE):
        with open(TEMPLATE_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_templates(templates):
    with open(TEMPLATE_FILE, "wb") as f:
        pickle.dump(templates, f)

def capture_face_embedding():
    cap = cv2.VideoCapture(0)
    embs = []
    for i in range(NUM_SAMPLES):
        input(f"Press Enter to capture face sample #{i+1}/{NUM_SAMPLES}…")
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed; try again.")
            continue
        locs = face_recognition.face_locations(frame)
        if not locs:
            print("No face detected; try again.")
            continue
        emb = face_recognition.face_encodings(frame, known_face_locations=locs)[0]
        embs.append(emb)
        print(f"  → Captured sample {len(embs)}/{NUM_SAMPLES}")
    cap.release()
    return np.mean(embs, axis=0) if embs else None

def main():
    templates = load_templates()
    name = input("Enter new user name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    face_emb = capture_face_embedding()
    if face_emb is None:
        print("Failed to capture any face embeddings.")
        return

    # Ensure user entry exists
    user_entry = templates.get(name, {})
    user_entry["face"] = face_emb
    templates[name] = user_entry
    save_templates(templates)
    print(f"✅ Saved face embedding for user '{name}'.")
    print(f"Current users: {list(templates.keys())}")

if __name__ == "__main__":
    main()