# Multimodal Biometric Verification (Face + Voice)

A **multimodal biometric verification system** that supports:

- **Face verification**
- **Voice verification**
- **Combined face + voice verification**

The project includes user enrollment scripts for capturing biometric templates and a **Streamlit web app** for live verification.

---

## Project Overview

This project stores user biometric embeddings in a local file (`user_templates.pkl`) and verifies a live user against enrolled templates.

### Included Components

1. **Face Enrollment Script**
   - Captures multiple face samples from webcam
   - Extracts face embeddings using `face_recognition`
   - Averages embeddings and saves to template file

2. **Voice Enrollment Script**
   - Records multiple voice samples from microphone
   - Extracts voice embeddings using `resemblyzer`
   - Averages embeddings and saves to template file

3. **Streamlit Verification App**
   - Lets user choose verification mode: **Face / Voice / Both**
   - Captures live face and/or voice
   - Compares with enrolled templates using cosine similarity
   - Returns best match if above threshold

---

## Features

- Face enrollment (multiple samples)
- Voice enrollment (multiple samples)
- Combined user template storage in one `.pkl` file
- Live biometric verification via Streamlit UI
- Face-only, voice-only, or multimodal verification
- Similarity score-based matching
- Configurable thresholds

---

## Tech Stack

- Python
- OpenCV
- face_recognition
- NumPy
- SoundDevice
- SoundFile
- Resemblyzer
- Scikit-learn
- Streamlit

---
