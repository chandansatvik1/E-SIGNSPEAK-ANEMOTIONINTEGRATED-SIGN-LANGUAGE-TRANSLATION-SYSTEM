
"""
E-SignSpeak Web Backend  Flask API
Pipeline matches notebook Cell 21 exactly:
  extract_keypoints_from_video  → pose(132)+lhand(63)+rhand(63)+face_sampled(210)=468
  extract_emotion_from_video    → FaceMesh crop → MobileNetV2 vote
  predict_sign                  → ISLSignModel softmax, label strip "N. " prefix
  generate_sentence             → few-shot FLAN-T5 + fallback dict
  make_audio                    → Coqui TTS / gTTS / pyttsx3
  GET /                         → serves index.html from same folder
  POST /predict                 → full pipeline, returns JSON + audio URL
"""

import os, cv2, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import torchvision.models as tv_models
from torchvision import transforms
from collections import Counter
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

try:
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    T5_AVAILABLE = True
except ImportError:
    T5_AVAILABLE = False

try:
    from TTS.api import TTS as CoquiTTS
    COQUI_AVAILABLE = True
except ImportError:
    COQUI_AVAILABLE = False

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# ── MediaPipe: compatible with all installed versions ─────────────
import mediapipe as mp
_mp_holistic  = None
_mp_face_mesh = None

def _load_mp_solutions():
    global _mp_holistic, _mp_face_mesh
    if _mp_holistic is not None:
        return
    for strategy in range(3):
        try:
            if strategy == 0:
                _mp_holistic  = mp.solutions.holistic
                _mp_face_mesh = mp.solutions.face_mesh
            elif strategy == 1:
                import importlib
                _mp_holistic  = importlib.import_module('mediapipe.solutions.holistic')
                _mp_face_mesh = importlib.import_module('mediapipe.solutions.face_mesh')
            else:
                from mediapipe.python.solutions import holistic as _h, face_mesh as _f
                _mp_holistic  = _h
                _mp_face_mesh = _f
            return
        except (AttributeError, ModuleNotFoundError, ImportError):
            continue
    raise RuntimeError(
        "Cannot find mediapipe.solutions.holistic.\n"
        "Fix: pip install mediapipe==0.10.9   then restart."
    )

# ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'webm'}
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_FRAMES     = 64
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ══════════════════════════════════════════════════════════════════
#  FEW-SHOT EXAMPLES + SENTENCE GENERATOR  (exact copy from notebook)
# ══════════════════════════════════════════════════════════════════

FEW_SHOT_EXAMPLES = {
    # ANGRY
    ('go',    'angry') : 'Go now!',
    ('stop',  'angry') : 'Stop it!',
    ('wait',  'angry') : 'Wait please!',
    ('no',    'angry') : 'No more!',
    ('bad',   'angry') : 'Bad choice!',
    ('loud',  'angry') : 'Loud enough!',
    ('run',   'angry') : 'Run away!',
    ('come',  'angry') : 'Come here!',
    ('help',  'angry') : 'Help now!',
    ('look',  'angry') : 'Look here!',
    ('yes',   'angry') : 'Yes seriously!',
    ('eat',   'angry') : 'Eat quickly!',
    ('stay',  'angry') : 'Stay still!',
    ('hello', 'angry') : 'Hello seriously!',
    ('sorry', 'angry') : 'Sorry unacceptable!',
    ('cry',   'angry') : 'Cry quietly!',
    ('thank', 'angry') : 'Thank enough!',
    # SAD
    ('stop',  'sad')   : 'Stop please.',
    ('help',  'sad')   : 'Help me.',
    ('stay',  'sad')   : 'Stay here.',
    ('cry',   'sad')   : 'Cry quietly.',
    ('sorry', 'sad')   : 'Sorry always.',
    ('loud',  'sad')   : 'Loud silence.',
    ('go',    'sad')   : 'Go gently.',
    ('wait',  'sad')   : 'Wait please.',
    ('come',  'sad')   : 'Come back.',
    ('look',  'sad')   : 'Look away.',
    ('hello', 'sad')   : 'Hello sadly.',
    ('run',   'sad')   : 'Run slowly.',
    ('eat',   'sad')   : 'Eat slowly.',
    ('yes',   'sad')   : 'Yes please.',
    ('no',    'sad')   : 'No please.',
    ('bad',   'sad')   : 'Bad feeling.',
    ('thank', 'sad')   : 'Thank kindly.',
    # HAPPY
    ('hello', 'happy') : 'Hello friend!',
    ('eat',   'happy') : 'Eat together!',
    ('come',  'happy') : 'Come celebrate!',
    ('thank', 'happy') : 'Thank you!',
    ('yes',   'happy') : 'Yes please!',
    ('loud',  'happy') : 'Loud joy!',
    ('go',    'happy') : 'Go enjoy!',
    ('look',  'happy') : 'Look amazing!',
    ('run',   'happy') : 'Run freely!',
    ('stay',  'happy') : 'Stay happy!',
    ('stop',  'happy') : 'Stop celebrating!',
    ('wait',  'happy') : 'Wait excitedly!',
    ('help',  'happy') : 'Help gladly!',
    ('no',    'happy') : 'No worries!',
    ('bad',   'happy') : 'Bad joke!',
    ('sorry', 'happy') : 'Sorry happily!',
    ('cry',   'happy') : 'Cry joyfully!',
    # FEAR
    ('stop',  'fear')  : 'Stop danger!',
    ('run',   'fear')  : 'Run fast!',
    ('help',  'fear')  : 'Help quickly!',
    ('go',    'fear')  : 'Go safe!',
    ('no',    'fear')  : 'No please!',
    ('wait',  'fear')  : 'Wait careful!',
    ('come',  'fear')  : 'Come safe!',
    ('look',  'fear')  : 'Look out!',
    ('stay',  'fear')  : 'Stay safe!',
    ('loud',  'fear')  : 'Loud danger!',
    ('hello', 'fear')  : 'Hello carefully!',
    ('eat',   'fear')  : 'Eat carefully!',
    ('yes',   'fear')  : 'Yes carefully!',
    ('bad',   'fear')  : 'Bad danger!',
    ('sorry', 'fear')  : 'Sorry scared!',
    ('cry',   'fear')  : 'Cry scared!',
    ('thank', 'fear')  : 'Thank carefully!',
    # DISGUST
    ('no',    'disgust'): 'No way!',
    ('bad',   'disgust'): 'Bad disgusting!',
    ('stop',  'disgust'): 'Stop that!',
    ('go',    'disgust'): 'Go away!',
    ('look',  'disgust'): 'Look disgusting!',
    ('come',  'disgust'): 'Come never!',
    ('wait',  'disgust'): 'Wait wrong!',
    ('eat',   'disgust'): 'Eat never!',
    ('run',   'disgust'): 'Run away!',
    ('loud',  'disgust'): 'Loud awful!',
    ('hello', 'disgust'): 'Hello disgusting!',
    ('yes',   'disgust'): 'Yes terrible!',
    ('stay',  'disgust'): 'Stay away!',
    ('help',  'disgust'): 'Help awful!',
    ('sorry', 'disgust'): 'Sorry unacceptable!',
    ('cry',   'disgust'): 'Cry awful!',
    ('thank', 'disgust'): 'Thank terrible!',
    # SURPRISE
    ('look',  'surprise'): 'Look amazing!',
    ('yes',   'surprise'): 'Yes incredible!',
    ('come',  'surprise'): 'Come see!',
    ('go',    'surprise'): 'Go check!',
    ('hello', 'surprise'): 'Hello unexpected!',
    ('wait',  'surprise'): 'Wait really!',
    ('stop',  'surprise'): 'Stop unbelievable!',
    ('run',   'surprise'): 'Run surprising!',
    ('eat',   'surprise'): 'Eat wow!',
    ('loud',  'surprise'): 'Loud surprise!',
    ('no',    'surprise'): 'No way!',
    ('bad',   'surprise'): 'Bad unexpected!',
    ('stay',  'surprise'): 'Stay incredible!',
    ('help',  'surprise'): 'Help surprisingly!',
    ('sorry', 'surprise'): 'Sorry unexpected!',
    ('cry',   'surprise'): 'Cry surprisingly!',
    ('thank', 'surprise'): 'Thank surprisingly!',
    # NEUTRAL
    ('come',  'neutral'): 'Come please.',
    ('wait',  'neutral'): 'Wait here.',
    ('go',    'neutral'): 'Go ahead.',
    ('help',  'neutral'): 'Help needed.',
    ('stop',  'neutral'): 'Stop here.',
    ('look',  'neutral'): 'Look over.',
    ('eat',   'neutral'): 'Eat now.',
    ('run',   'neutral'): 'Run along.',
    ('stay',  'neutral'): 'Stay there.',
    ('hello', 'neutral'): 'Hello there.',
    ('yes',   'neutral'): 'Yes noted.',
    ('no',    'neutral'): 'No problem.',
    ('bad',   'neutral'): 'Bad noted.',
    ('loud',  'neutral'): 'Loud noted.',
    ('sorry', 'neutral'): 'Sorry noted.',
    ('cry',   'neutral'): 'Cry privately.',
    ('thank', 'neutral'): 'Thank you.',
}

PUNCT = {
    'angry'   : '!',
    'happy'   : '!',
    'fear'    : '!',
    'surprise': '!',
    'disgust' : '!',
    'sad'     : '.',
    'neutral' : '.',
}


def fallback_from_examples(sign, emotion):
    """Exact copy from notebook."""
    if (sign.lower(), emotion.lower()) in FEW_SHOT_EXAMPLES:
        return FEW_SHOT_EXAMPLES[(sign.lower(), emotion.lower())]
    same_emotion = [v for k, v in FEW_SHOT_EXAMPLES.items() if k[1] == emotion.lower()]
    if same_emotion:
        words    = same_emotion[0].split()
        words[0] = sign.capitalize()
        return ' '.join(words).rstrip('.,!?') + PUNCT.get(emotion.lower(), '.')
    return f'{sign.capitalize()} {emotion}{PUNCT.get(emotion.lower(), ".")}'


def build_few_shot_prompt(sign, emotion):
    """Exact copy from notebook."""
    selected = []
    same_emotion = [(k, v) for k, v in FEW_SHOT_EXAMPLES.items()
                    if k[1] == emotion and k != (sign, emotion)]
    selected += same_emotion[:3]
    same_sign = [(k, v) for k, v in FEW_SHOT_EXAMPLES.items()
                 if k[0] == sign and k != (sign, emotion)]
    selected += same_sign[:2]
    seen, unique = set(), []
    for k, v in selected:
        if k not in seen:
            seen.add(k); unique.append((k, v))
    unique = unique[:5]
    examples_str = '\n'.join(
        f'Sign: {k[0]}, Emotion: {k[1]} \u2192 {v}' for k, v in unique)
    return (
        f'Task: Given a sign word and an emotion, write a SHORT 2-3 word natural phrase.\n'
        f'Rules:\n'
        f'- Must start with the sign word\n'
        f'- Must reflect the emotion\n'
        f'- Maximum 4 words only\n'
        f'- No pronouns like I, he, she, they\n'
        f'- Sound like real human speech\n'
        f'- End with ! for angry/happy/fear/surprise/disgust\n'
        f'- End with . for sad/neutral\n\n'
        f'Examples:\n{examples_str}\n\n'
        f'Now generate:\nSign: {sign}, Emotion: {emotion} \u2192'
    )


def generate_sentence(sign, emotion):
    """Exact copy from notebook."""
    prompt  = build_few_shot_prompt(sign, emotion)
    inputs  = T5_TOKENIZER(prompt, return_tensors='pt',
                           max_length=512, truncation=True).to(DEVICE)
    with torch.no_grad():
        output = T5_MODEL.generate(**inputs, max_new_tokens=8,
                                   num_beams=4, early_stopping=True)
    generated = T5_TOKENIZER.decode(output[0], skip_special_tokens=True).strip()
    words     = generated.split()[:3]
    sentence  = ' '.join(words).strip()
    if sign.lower() not in sentence.lower():
        sentence = f'{sign.capitalize()} {sentence}'
    if len(sentence.split()) < 2:
        return fallback_from_examples(sign, emotion)
    sentence = sentence.rstrip('.,!?') + PUNCT.get(emotion.lower(), '.')
    return sentence[0].upper() + sentence[1:]


# ══════════════════════════════════════════════════════════════════
#  ISL MODEL ARCHITECTURE  (exact copy from notebook)
# ══════════════════════════════════════════════════════════════════

class LayerNormBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, rec_dropout=0.2):
        super().__init__()
        self.lstm    = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.norm    = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(rec_dropout)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0_reverse)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0_reverse)
        nn.init.zeros_(self.lstm.bias_hh_l0)
        nn.init.zeros_(self.lstm.bias_ih_l0)
        h = hidden_size
        self.lstm.bias_hh_l0.data[h:2*h].fill_(1.0)
        self.lstm.bias_hh_l0_reverse.data[h:2*h].fill_(1.0)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.dropout(self.norm(out))


class ISLSignModel(nn.Module):
    def __init__(self, input_dim=468, hidden_dim=256, num_layers=3,
                 num_classes=262, dropout=0.4, rec_dropout=0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 256, kernel_size=3, padding=1),
            nn.GELU(), nn.BatchNorm1d(256),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.GELU(), nn.BatchNorm1d(256),
            nn.Dropout(0.2),
        )
        self.lstms    = nn.ModuleList()
        self.res_proj = nn.ModuleList()
        in_size = 256
        for _ in range(num_layers):
            self.lstms.append(LayerNormBiLSTM(in_size, hidden_dim, rec_dropout))
            out_size = hidden_dim * 2
            self.res_proj.append(
                nn.Linear(in_size, out_size) if in_size != out_size else nn.Identity()
            )
            in_size = out_size
        self.attn      = nn.MultiheadAttention(hidden_dim * 2, num_heads=4,
                                               dropout=0.1, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512), nn.GELU(),
            nn.BatchNorm1d(512), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.cnn(x.permute(0, 2, 1)).permute(0, 2, 1)
        for lstm, proj in zip(self.lstms, self.res_proj):
            x = lstm(x) + proj(x)
        attn_out, _ = self.attn(x, x, x)
        x = self.attn_norm(x + attn_out)
        return self.head(x.mean(dim=1))


# ══════════════════════════════════════════════════════════════════
#  GLOBAL MODEL HANDLES
# ══════════════════════════════════════════════════════════════════
ISL_MODEL     = None
ISL_IDX2LABEL = None
EMOTION_MODEL = None
T5_MODEL      = None
T5_TOKENIZER  = None
TTS_ENGINE    = None


def load_models():
    global ISL_MODEL, ISL_IDX2LABEL, EMOTION_MODEL
    global T5_MODEL, T5_TOKENIZER, TTS_ENGINE

    isl_path = os.environ.get('ISL_MODEL_PATH', 'best_isl_model.pth')
    fer_path = os.environ.get('FER_MODEL_PATH', 'emotion_model.pth')

    # ── ISL model (notebook STEP 1) ───────────────────────────────
    if os.path.exists(isl_path):
        checkpoint  = torch.load(isl_path, map_location=DEVICE)
        ISL_IDX2LABEL = checkpoint['idx2label']
        NUM_CLASSES   = len(checkpoint['label2idx'])
        ISL_MODEL     = ISLSignModel(
            input_dim=468, hidden_dim=256, num_layers=3,
            num_classes=NUM_CLASSES, dropout=0.4, rec_dropout=0.2,
        ).to(DEVICE)
        ISL_MODEL.load_state_dict(checkpoint['model_state'])
        ISL_MODEL.eval()
        print(f'✓ ISL model loaded  {NUM_CLASSES} classes on {DEVICE}')
    else:
        print(f'⚠  ISL model not found: {isl_path}')

    # ── Emotion model (notebook STEP 2) ───────────────────────────
    if os.path.exists(fer_path):
        EMOTION_MODEL = tv_models.mobilenet_v2(weights=None)
        # notebook uses classifier[1] = Linear  (keeps Dropout at [0])
        EMOTION_MODEL.classifier[1] = nn.Linear(EMOTION_MODEL.last_channel, 7)
        emo_ckpt = torch.load(fer_path, map_location=DEVICE)
        if isinstance(emo_ckpt, dict) and 'model_state_dict' in emo_ckpt:
            EMOTION_MODEL.load_state_dict(emo_ckpt['model_state_dict'])
        elif isinstance(emo_ckpt, dict) and 'model_state' in emo_ckpt:
            EMOTION_MODEL.load_state_dict(emo_ckpt['model_state'])
        else:
            EMOTION_MODEL.load_state_dict(emo_ckpt)
        EMOTION_MODEL = EMOTION_MODEL.to(DEVICE)
        EMOTION_MODEL.eval()
        print('✓ Emotion model loaded')
    else:
        print(f'⚠  Emotion model not found: {fer_path}')

    # ── FLAN-T5 (notebook STEP 3) ─────────────────────────────────
    if T5_AVAILABLE:
        try:
            T5_TOKENIZER = T5Tokenizer.from_pretrained('google/flan-t5-base')
            T5_MODEL     = T5ForConditionalGeneration.from_pretrained(
                               'google/flan-t5-base').to(DEVICE)
            T5_MODEL.eval()
            print('✓ FLAN-T5-base loaded')
        except Exception as e:
            print(f'⚠  FLAN-T5 skipped: {e}')

    # ── TTS (notebook STEP 4) ─────────────────────────────────────
    if COQUI_AVAILABLE:
        try:
            TTS_ENGINE = CoquiTTS(model_name='tts_models/en/ljspeech/tacotron2-DDC')
            print('✓ Coqui TTS loaded')
        except Exception as e:
            print(f'⚠  Coqui TTS skipped: {e}')

    print(f'   gTTS available: {GTTS_AVAILABLE}')


# ══════════════════════════════════════════════════════════════════
#  VIDEO PROCESSING  (exact copy from notebook STEP 7)
# ══════════════════════════════════════════════════════════════════

def extract_keypoints_from_video(video_path):
    """Exact copy from notebook  pose+lh+rh+face_sampled = 468 dims."""
    _load_mp_solutions()
    holistic = _mp_holistic.Holistic(
        static_image_mode=False, model_complexity=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    cap, frames = cv2.VideoCapture(str(video_path)), []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                          for lm in results.pose_landmarks.landmark]).flatten() \
               if results.pose_landmarks else np.zeros(132)
        lh   = np.array([[lm.x, lm.y, lm.z]
                          for lm in results.left_hand_landmarks.landmark]).flatten() \
               if results.left_hand_landmarks else np.zeros(63)
        rh   = np.array([[lm.x, lm.y, lm.z]
                          for lm in results.right_hand_landmarks.landmark]).flatten() \
               if results.right_hand_landmarks else np.zeros(63)
        if results.face_landmarks:
            lms_f = list(results.face_landmarks.landmark)
            idx_f = np.linspace(0, len(lms_f) - 1, 70, dtype=int)
            face  = np.array([[lms_f[i].x, lms_f[i].y, lms_f[i].z]
                               for i in idx_f]).flatten()
        else:
            face = np.zeros(210)
        frames.append(np.concatenate([pose, lh, rh, face]))
    cap.release()
    holistic.close()
    if not frames:
        return None
    frames = np.array(frames)
    if len(frames) < MAX_FRAMES:
        frames = np.vstack([frames,
                            np.zeros((MAX_FRAMES - len(frames), frames.shape[1]))])
    else:
        frames = frames[:MAX_FRAMES]
    return frames


def extract_emotion_from_video(video_path):
    """Exact copy from notebook  FaceMesh crop → MobileNetV2 vote."""
    _load_mp_solutions()
    face_mesh = _mp_face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        min_detection_confidence=0.5,
    )
    cap, votes = cv2.VideoCapture(str(video_path)), []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            h, w  = frame.shape[:2]
            lms   = results.multi_face_landmarks[0].landmark
            xs    = [lm.x * w for lm in lms]
            ys    = [lm.y * h for lm in lms]
            x1, y1 = max(0, int(min(xs)) - 20), max(0, int(min(ys)) - 20)
            x2, y2 = min(w, int(max(xs)) + 20), min(h, int(max(ys)) + 20)
            crop  = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop  = cv2.resize(crop, (48, 48))
            rgb3  = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                 cv2.COLOR_GRAY2RGB)
            t = torch.tensor(rgb3, dtype=torch.float32)\
                    .permute(2, 0, 1).unsqueeze(0) / 255.0
            with torch.no_grad():
                votes.append(
                    EMOTION_LABELS[EMOTION_MODEL(t.to(DEVICE)).argmax(1).item()])
    cap.release()
    face_mesh.close()
    return Counter(votes).most_common(1)[0][0] if votes else 'neutral'


def predict_sign(keypoints):
    """Exact copy from notebook."""
    t = torch.tensor(keypoints, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs     = torch.softmax(ISL_MODEL(t), dim=1)
        conf, idx = probs.max(dim=1)
    raw = ISL_IDX2LABEL[idx.item()]
    return raw.split('. ')[-1].lower().strip(), round(conf.item() * 100, 1)


def make_audio(text, path):
    """Save TTS audio to file (Coqui → gTTS → pyttsx3)."""
    if TTS_ENGINE:
        try:
            TTS_ENGINE.tts_to_file(text=text, file_path=path)
            return True
        except Exception as e:
            print(f'Coqui error: {e}')
    if GTTS_AVAILABLE:
        try:
            gTTS(text=text, lang='en').save(path)
            return True
        except Exception as e:
            print(f'gTTS error: {e}')
    try:
        import pyttsx3
        eng = pyttsx3.init()
        eng.save_to_file(text, path)
        eng.runAndWait()
        return True
    except Exception as e:
        print(f'pyttsx3 error: {e}')
    return False


# ══════════════════════════════════════════════════════════════════
#  FULL PIPELINE  (mirrors notebook process_video)
# ══════════════════════════════════════════════════════════════════

def process_video_pipeline(video_path):
    """
    Video → keypoints → sign → emotion → sentence → audio
    Returns dict with all results.
    """
    vpath = Path(video_path)

    kp = extract_keypoints_from_video(vpath)
    if kp is None:
        raise ValueError('No frames extracted from video.')

    sign, conf = predict_sign(kp)

    # top-5 predictions
    t = torch.tensor(kp, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(ISL_MODEL(t), dim=1)[0]
    top = probs.topk(5)
    def clean(raw): return raw.split('. ')[-1].lower().strip()
    top5 = [{'label': clean(ISL_IDX2LABEL[top.indices[i].item()]),
              'confidence': round(top.values[i].item() * 100, 1)}
             for i in range(5)]

    emotion = extract_emotion_from_video(vpath)

    # Emotion distribution (count per label across all votes  re-run fast)
    _load_mp_solutions()
    face_mesh2 = _mp_face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)
    cap2, votes2 = cv2.VideoCapture(str(vpath)), []
    while cap2.isOpened():
        ret, frame = cap2.read()
        if not ret: break
        res2 = face_mesh2.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res2.multi_face_landmarks:
            h, w = frame.shape[:2]
            lms  = res2.multi_face_landmarks[0].landmark
            xs   = [lm.x*w for lm in lms]; ys = [lm.y*h for lm in lms]
            x1,y1 = max(0,int(min(xs))-20), max(0,int(min(ys))-20)
            x2,y2 = min(w,int(max(xs))+20), min(h,int(max(ys))+20)
            crop  = frame[y1:y2, x1:x2]
            if crop.size == 0: continue
            crop  = cv2.resize(crop, (48,48))
            rgb3  = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                 cv2.COLOR_GRAY2RGB)
            tt = torch.tensor(rgb3, dtype=torch.float32).permute(2,0,1).unsqueeze(0)/255.0
            with torch.no_grad():
                votes2.append(EMOTION_LABELS[EMOTION_MODEL(tt.to(DEVICE)).argmax(1).item()])
    cap2.release(); face_mesh2.close()
    emo_dist = dict(Counter(votes2))

    # Sentence generation
    if T5_MODEL is not None:
        sentence = generate_sentence(sign, emotion)
    else:
        sentence = fallback_from_examples(sign, emotion)

    return {
        'isl_prediction'      : sign,
        'isl_confidence'      : conf,
        'top5_predictions'    : top5,
        'emotion'             : emotion,
        'emotion_distribution': emo_dist,
        'generated_sentence'  : sentence,
    }


# ══════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════

def _allowed(fn):
    return '.' in fn and fn.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    base       = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(base, 'index.html')
    if os.path.exists(index_path):
        return send_file(index_path)
    return (
        "<h2>E-SignSpeak API running ✓</h2>"
        "<p>Place <code>index.html</code> in the same folder as <code>app.py</code>.</p>"
        "<p>API: <code>POST /predict</code> &nbsp;|&nbsp; <code>GET /health</code></p>",
        200
    )


@app.route('/<path:filename>')
def static_files(filename):
    api_routes = {'predict', 'predict_text', 'health', 'audio'}
    if filename.split('/')[0] in api_routes:
        return jsonify({'error': 'Method not allowed'}), 405
    base = os.path.dirname(os.path.abspath(__file__))
    fp   = os.path.join(base, filename)
    if os.path.exists(fp) and os.path.isfile(fp):
        return send_file(fp)
    return jsonify({'error': f'Not found: {filename}'}), 404


@app.route('/health')
def health():
    return jsonify({
        'status'       : 'running',
        'device'       : str(DEVICE),
        'isl_model'    : ISL_MODEL is not None,
        'emotion_model': EMOTION_MODEL is not None,
        't5_model'     : T5_MODEL is not None,
        'tts_coqui'    : TTS_ENGINE is not None,
        'tts_gtts'     : GTTS_AVAILABLE,
        'isl_classes'  : len(ISL_IDX2LABEL) if ISL_IDX2LABEL else 0,
    })


@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    f = request.files['video']
    if not f.filename or not _allowed(f.filename):
        return jsonify({'error': 'Invalid file type. Allowed: mp4, mov, avi, webm'}), 400

    fn = secure_filename(f.filename)
    vp = os.path.join(UPLOAD_FOLDER, fn)
    f.save(vp)

    try:
        result = process_video_pipeline(vp)

        afn = f'out_{fn.rsplit(".", 1)[0]}.wav'
        ap  = os.path.join(OUTPUT_FOLDER, afn)
        ok  = make_audio(result['generated_sentence'], ap)

        result['tts_available'] = ok
        result['audio_url']     = f'/audio/{afn}' if ok else None
        return jsonify(result)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    finally:
        try: os.remove(vp)
        except: pass


@app.route('/audio/<filename>')
def serve_audio(filename):
    p = os.path.join(OUTPUT_FOLDER, secure_filename(filename))
    if not os.path.exists(p):
        return jsonify({'error': 'Audio not found'}), 404
    return send_file(p, mimetype='audio/wav')


@app.route('/predict_text', methods=['POST'])
def predict_text():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400
    f  = request.files['video']
    fn = secure_filename(f.filename)
    vp = os.path.join(UPLOAD_FOLDER, fn)
    f.save(vp)
    try:
        result = process_video_pipeline(vp)
        return jsonify(result)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    finally:
        try: os.remove(vp)
        except: pass


if __name__ == '__main__':
    print('Loading models...')
    load_models()
    print(f'\n✓ E-SignSpeak ready  →  http://localhost:5000\n')
    app.run(debug=False, host='0.0.0.0', port=5000)
