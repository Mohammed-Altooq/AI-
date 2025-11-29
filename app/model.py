# app/model.py
from typing import Dict, List
import re

from transformers import pipeline
from app.rules import classify_rules  # lightweight keyword rules

# ============================================================
# 1) Base zero-shot model (multilingual, Arabic + English)
#    -> used for topic, urgency, and a first sentiment estimate
# ============================================================
_ZS_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
_zs = pipeline("zero-shot-classification", model=_ZS_MODEL_NAME)

# ============================================================
# 2) Dedicated sentiment model (second transformer component)
#    -> used only for sentiment; we ensemble it with zero-shot
# ============================================================
_SENT_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
_sent_pipe = pipeline("sentiment-analysis", model=_SENT_MODEL_NAME)

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
URGENCY_LABELS = ["urgent", "non_urgent"]
TOPIC_LABELS = [
    "safety",
    "environment",
    "working_conditions",
    "traffic",
    "service_quality",
    "other",
]

# ------- Lexicons / cues -------
DANGER_EN = [
    "urgent",
    "immediately",
    "emergency",
    "danger",
    "hazard",
    "gas leak",
    "leak",
    "spill",
    "fire",
    "injury",
    "toxic",
    "explosion",
    "breathing",
    "dizzy",
    "faint",
    "choking",
]
DANGER_AR = [
    "عاجل",
    "فوري",
    "طارئ",
    "خطر",
    "مخاطر",
    "تسرب",
    "غاز",
    "انسكاب",
    "حريق",
    "إصابة",
    "سام",
    "انفجار",
    "تنفس",
    "دوخة",
    "اختناق",
]

POS_EN = [
    "thank",
    "thanks",
    "appreciate",
    "appreciation",
    "great",
    "good",
    "excellent",
    "well done",
    "resolved",
    "fixed",
    "professional",
]
POS_AR = [
    "شكرا",
    "شكرًا",
    "تقدير",
    "ممتاز",
    "جيد",
    "أحسنتم",
    "تم الحل",
    "تم الإصلاح",
    "احترافية",
]

NEG_EN = [
    "bad",
    "poor",
    "angry",
    "unacceptable",
    "complaint",
    "annoyed",
    "delay",
    "late",
    "smell",
    "odor",
    "dizzy",
    "sick",
    "unsafe",
    "noise",
    "loud",
    "breathing",
]
NEG_AR = [
    "سيئ",
    "ضعيف",
    "غاضب",
    "غير مقبول",
    "شكوى",
    "منزعج",
    "تأخير",
    "متأخر",
    "رائحة",
    "دوخة",
    "مريض",
    "غير آمن",
    "إزعاج",
    "صوت عالي",
    "تنفس",
]

QUESTION_EN = [
    "would",
    "when",
    "can",
    "could",
    "please advise",
    "what",
    "why",
    "how",
    "?",
]
QUESTION_AR = ["هل", "متى", "كيف", "ليه", "لماذا", "رجاءً", "لو سمحت", "؟"]


# ============================================================
# Helpers
# ============================================================
def _zs_single(
    text: str, labels: List[str], hypothesis: str, multi_label: bool = False
) -> Dict[str, float]:
    """Run zero-shot model for a specific label set and hypothesis template."""
    res = _zs(
        text,
        candidate_labels=labels,
        hypothesis_template=hypothesis,
        multi_label=multi_label,
    )
    scores_by_label = {lab: float(sc) for lab, sc in zip(res["labels"], res["scores"])}
    return {lab: scores_by_label.get(lab, 0.0) for lab in labels}


def _pick(probs: Dict[str, float]) -> str:
    return max(probs.items(), key=lambda kv: kv[1])[0]


def _has_any(text: str, words: List[str]) -> bool:
    t = text.lower()
    return any(w in t for w in words)


def _is_question(text: str) -> bool:
    t = text.strip().lower()
    return t.endswith("?") or _has_any(t, QUESTION_EN) or _has_any(t, QUESTION_AR)


def _is_spam_or_noise(text: str) -> bool:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if len(t) < 6:  # too short
        return True
    # high non-letter ratio OR repeated token spam (e.g., "yo yo yo")
    non_alpha = sum(1 for c in t if not c.isalnum() and c not in " ?!.,")
    if non_alpha / max(len(t), 1) > 0.35:
        return True
    tokens = t.split()
    if len(tokens) >= 3 and len(set(tokens)) <= 2:
        return True
    return False


# ============================================================
# Sentiment model (2nd transformer) -> probability over
# ["negative","neutral","positive"]
# ============================================================
def _sentiment_model_probs(text: str) -> Dict[str, float]:
    """
    Run the dedicated sentiment model and map its output into
    negative / neutral / positive.
    """
    out = _sent_pipe(text)
    if isinstance(out, list):
        out = out[0]

    label = str(out["label"]).lower()
    score = float(out["score"])

    # Initialize equal base distribution
    probs = {lab: 1.0 / len(SENTIMENT_LABELS) for lab in SENTIMENT_LABELS}

    # Many multilingual sentiment models use labels "negative", "neutral", "positive"
    if label in probs:
        # put most mass on the predicted class, rest spread on the others
        probs = {lab: 0.0 for lab in SENTIMENT_LABELS}
        probs[label] = score
        remaining = (1.0 - score) / (len(SENTIMENT_LABELS) - 1)
        for lab in SENTIMENT_LABELS:
            if lab != label:
                probs[lab] = remaining
        return probs

    # Some models output "1 star", "2 stars" ... handle that pattern generically
    if "1" in label or "2" in label:
        main = "negative"
    elif "3" in label:
        main = "neutral"
    else:
        main = "positive"

    probs = {lab: 0.0 for lab in SENTIMENT_LABELS}
    probs[main] = score
    remaining = (1.0 - score) / (len(SENTIMENT_LABELS) - 1)
    for lab in SENTIMENT_LABELS:
        if lab != main:
            probs[lab] = remaining
    return probs


# ============================================================
# Main prediction function used by FastAPI
# -> combines:
#   (1) zero-shot model,
#   (2) dedicated sentiment model,
#   (3) rules / heuristics
# ============================================================
def predict(subject: str, body: str) -> Dict[str, object]:
    text = f"{subject or ''} {body or ''}".strip()
    lower_t = text.lower()

    # --- Short greeting-only messages → neutral/non-urgent/other
    if (
        re.search(r"\b(hello|hi|hey|السلام عليكم)\b", lower_t)
        and len(lower_t.split()) <= 6
    ):
        return dict(
            sentiment="neutral",
            sentiment_probs={"negative": 0.0, "neutral": 1.0, "positive": 0.0},
            urgency="non_urgent",
            urgency_probs={"urgent": 0.0, "non_urgent": 1.0},
            topic="other",
            topic_probs={k: (1.0 if k == "other" else 0.0) for k in TOPIC_LABELS},
        )

    # ---- Zero-shot base predictions
    sent_probs_zs = _zs_single(
        text, SENTIMENT_LABELS, "The overall sentiment of this text is {}."
    )
    topic_probs = _zs_single(text, TOPIC_LABELS, "This text is mainly about {}.")
    urg_probs = _zs_single(text, URGENCY_LABELS, "This message is {}.")

    # ---- Second model: dedicated sentiment classifier
    sent_probs_model = _sentiment_model_probs(text)

    # Ensemble of the two sentiment models (60% zero-shot, 40% sentiment model)
    sent_probs = {}
    for lab in SENTIMENT_LABELS:
        sent_probs[lab] = 0.6 * sent_probs_zs.get(lab, 0.0) + 0.4 * sent_probs_model.get(
            lab, 0.0
        )

    # ===== Topic heuristics (bilingual boosts) =====
    SAFETY_HINTS = [
        "gas leak",
        "leak",
        "explosion",
        "fire",
        "injury",
        "breathing",
        "choking",
        "dizzy",
        "faint",
        "toxic",
        "hazard",
        "تسرب غاز",
        "تسرب",
        "انفجار",
        "حريق",
        "إصابة",
        "اختناق",
        "دوخة",
        "دوار",
        "سام",
    ]
    ENV_HINTS = [
        "smoke",
        "odor",
        "odour",
        "smell",
        "pollution",
        "air quality",
        "دخان",
        "رائحة",
        "تلوث",
        "جودة الهواء",
    ]
    WORKCOND_HINTS = [
        "generator",
        "backup generator",
        "maintenance delay",
        "delay in fixing",
        "air conditioning",
        " ac ",
        "a/c",
        "temperature",
        "too hot",
        "not working",
        "downtime",
        "down time",
        "مولد",
        "المولد",
        "تأخير الصيانة",
        "تأخير في الإصلاح",
        "تكييف",
        "مكيف",
        "حرارة",
        "لا يعمل",
    ]
    TRAFFIC_HINTS = [
        "traffic",
        "road",
        "congestion",
        "bridge",
        "detour",
        "closure",
        "ازدحام",
        "طريق",
        "تحويلة",
        "إغلاق",
        "جسر",
    ]
    SERVICE_HINTS = [
        "thanks",
        "thank you",
        "appreciate",
        "great service",
        "quick response",
        "professional",
        "شكرا",
        "شكرًا",
        "خدمة ممتازة",
        "استجابة سريعة",
        "احترافية",
    ]

    def _hit(hints):
        return any(h in lower_t for h in hints)

    topic_boosts = {k: 0.0 for k in TOPIC_LABELS}
    if _hit(SAFETY_HINTS):
        topic_boosts["safety"] += 0.30
    if _hit(ENV_HINTS):
        topic_boosts["environment"] += 0.25
    if _hit(WORKCOND_HINTS):
        topic_boosts["working_conditions"] += 0.35
    if _hit(TRAFFIC_HINTS):
        topic_boosts["traffic"] += 0.40
    if _hit(SERVICE_HINTS):
        topic_boosts["service_quality"] += 0.40

    # Safety beats environment when danger cues are present
    danger_cues = _has_any(text, DANGER_EN) or _has_any(text, DANGER_AR)
    if danger_cues and topic_boosts["safety"] > 0 and topic_boosts["environment"] > 0:
        topic_boosts["safety"] += 0.20

    # Apply boosts & renormalize
    for k in topic_probs:
        topic_probs[k] = float(min(1.0, topic_probs[k] + topic_boosts.get(k, 0.0)))
    s = sum(topic_probs.values()) or 1.0
    for k in topic_probs:
        topic_probs[k] /= s

    topic = _pick(topic_probs)

    # ---- Spam/noise hard gate (after topic so we can still display probs if needed)
    if _is_spam_or_noise(text):
        return dict(
            sentiment="neutral",
            sentiment_probs={"negative": 0.0, "neutral": 1.0, "positive": 0.0},
            urgency="non_urgent",
            urgency_probs={"urgent": 0.0, "non_urgent": 1.0},
            topic="other",
            topic_probs=topic_probs,
        )

    # ---- Gratitude = never urgent
    if (
        "thank" in lower_t
        or "شكرا" in lower_t
        or "شكرًا" in lower_t
    ) and re.search(r"\b(thank(s|ed)? you|شكرا|شكرًا)\b", lower_t):
        urg_probs = {"urgent": 0.0, "non_urgent": 1.0}

    # ---- Urgency calibration (uses rules component as a strong signal)
    URG_THRESHOLD = 0.70
    rule = classify_rules(subject, body)
    danger_cues = danger_cues or (
        rule["urgency"] == "urgent" and rule["topic"] in ("safety", "environment")
    )
    benign_topic = topic in ("traffic", "service_quality", "working_conditions", "other")

    urgent_prob = urg_probs["urgent"]
    if danger_cues:
        urg_probs["urgent"] = max(urgent_prob, URG_THRESHOLD)
        urg_probs["non_urgent"] = 1.0 - urg_probs["urgent"]
    else:
        if urgent_prob < URG_THRESHOLD or benign_topic or _is_question(text):
            urg_probs["urgent"] = 0.0
            urg_probs["non_urgent"] = 1.0

    # ---- Sentiment fixes with lexicons (rules + ML)
    pos_hit = _has_any(text, POS_EN) or _has_any(text, POS_AR)
    neg_hit = _has_any(text, NEG_EN) or _has_any(text, NEG_AR)

    # Questions without danger → neutral
    if _is_question(text) and not danger_cues:
        sent_probs = {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
    else:
        if not pos_hit and not neg_hit:
            # traffic / service / other without explicit negativity → neutral
            if topic in ("traffic", "service_quality", "other"):
                sent_probs = {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        elif neg_hit and not pos_hit:
            sent_probs = {"negative": 0.9, "neutral": 0.1, "positive": 0.0}
        elif pos_hit and not neg_hit:
            sent_probs = {"negative": 0.0, "neutral": 0.1, "positive": 0.9}

    # Safety/env + urgent → skew more negative if still neutralish
    if rule["urgency"] == "urgent" and rule["topic"] in ("safety", "environment"):
        if sent_probs["neutral"] >= max(sent_probs["negative"], sent_probs["positive"]):
            sent_probs["negative"] = min(1.0, sent_probs["negative"] + 0.15)
            total = sum(sent_probs.values()) or 1.0
            for k in sent_probs:
                sent_probs[k] /= total

    return dict(
        sentiment=_pick(sent_probs),
        sentiment_probs=sent_probs,
        urgency=_pick(urg_probs),
        urgency_probs=urg_probs,
        topic=_pick(topic_probs),
        topic_probs=topic_probs,
    )
