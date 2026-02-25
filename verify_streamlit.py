import os
import pickle
import cv2
import sounddevice as sd
import tempfile
import soundfile as sf
import face_recognition
import numpy as np
import streamlit as st
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.metrics.pairwise import cosine_similarity

# Constants
TEMPLATE_FILE = "user_templates.pkl"
FACE_THRESH = 0.6
VOICE_THRESH = 0.7
VOICE_DURATION = 3      # seconds
FS = 16000  # Hz

# Load templates
@st.cache_resource
def load_templates():
    if not os.path.exists(TEMPLATE_FILE):
        st.error("No templates found. Please enroll users first.")
        return {}
    with open(TEMPLATE_FILE, "rb") as f:
        return pickle.load(f)

templates = load_templates()
if not templates:
    st.stop()

# Cache voice encoder init
@st.cache_resource
def get_voice_encoder():
    return VoiceEncoder()

# Capture one face embedding
def capture_face():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        st.error("Failed to capture from camera.")
        return None
    locs = face_recognition.face_locations(frame)
    if not locs:
        st.warning("No face detected. Try again.")
        return None
    emb = face_recognition.face_encodings(frame, known_face_locations=locs)[0]
    return emb.reshape(1, -1)

# Capture one voice embedding
def capture_voice(encoder):
    st.info(f"Recording voice for {VOICE_DURATION} seconds…")
    rec = sd.rec(int(VOICE_DURATION * FS), samplerate=FS, channels=1)
    sd.wait()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        sf.write(tf.name, rec.flatten(), FS, subtype="PCM_16")
        wav = preprocess_wav(tf.name)
    os.remove(tf.name)
    emb = encoder.embed_utterance(wav)
    return emb.reshape(1, -1)

# Init session state
if 'run_verification' not in st.session_state:
    st.session_state.run_verification = False

st.title("🔒 Biometric Verification")
modality = st.radio("Select verification modality:", ("Face", "Voice", "Both"))
st.write(f"*You selected:* {modality}")

if st.button("Start Verification"):
    st.session_state.run_verification = True

if st.session_state.run_verification:
    encoder = get_voice_encoder()
    live_face = None
    live_voice = None

    if modality in ("Face", "Both"):
        st.write("*Capturing face…*")
        live_face = capture_face()
    if modality in ("Voice", "Both"):
        st.write("*Capturing voice…*")
        live_voice = capture_voice(encoder)

    if modality == "Face" and live_face is None:
        st.stop()
    if modality == "Voice" and live_voice is None:
        st.stop()
    if modality == "Both" and (live_face is None or live_voice is None):
        st.stop()

    best_user, best_score = None, -1.0

    for user, tpl in templates.items():
        if modality in ("Face", "Both") and "face" not in tpl:
            continue
        if modality in ("Voice", "Both") and "voice" not in tpl:
            continue

        fscore = (
            cosine_similarity(live_face, tpl["face"].reshape(1, -1))[0, 0]
            if modality in ("Face", "Both") else None
        )
        vscore = (
            cosine_similarity(live_voice, tpl["voice"].reshape(1, -1))[0, 0]
            if modality in ("Voice", "Both") else None
        )

        if modality == "Face":
            combined = fscore
            st.write(f"- *{user}* → score: {combined:.2f}")
        elif modality == "Voice":
            combined = vscore
            st.write(f"- *{user}* → score: {combined:.2f}")
        else:  # Both
            combined = min(fscore, vscore)
            st.write(f"- *{user}* → face: {fscore:.2f}, voice: {vscore:.2f}, combined: {combined:.2f}")

        if combined > best_score:
            best_score, best_user = combined, user

    threshold = {
        "Face": FACE_THRESH,
        "Voice": VOICE_THRESH,
        "Both": min(FACE_THRESH, VOICE_THRESH)
    }[modality]

    if best_score >= threshold:
        st.success(f"✅ Recognized *{best_user}* (score: {best_score:.2f})")
    else:
        st.error("❌ No match above threshold.")

    # Allow another verification attempt
    st.session_state.run_verification = False
