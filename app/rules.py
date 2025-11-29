from langdetect import detect

# --- Lexicons ---
SAFETY_EN = ["gas leak","gas","leak","spill","fire","injury","toxic","explosion","burn","hazard","danger"]
SAFETY_AR = ["تسرب","غاز","انسكاب","حريق","إصابة","سام","انفجار","حروق","خطر","مخاطر"]

ENV_EN = ["pollution","smoke","emission","waste","oil","environment","contamination","spill","odor","smell"]
ENV_AR = ["تلوث","دخان","انبعاث","نفايات","نفط","بيئة","رائحة","انسكاب"]

TRAFFIC_EN = ["traffic","congestion","roadblock","detour","blocked","closure"]
TRAFFIC_AR = ["ازدحام","زحمة","تحويلة","إغلاق","حاجز","طريق مغلق"]

SERVICE_EN = ["service","support","response","helpdesk","complaint","complain","thanks","appreciation"]
SERVICE_AR = ["خدمة","دعم","استجابة","شكوى","شكرا","تقدير"]

NEG_EN = ["bad","poor","angry","unacceptable","problem","issue","delay","late","smell","odor","dizzy","sick","unsafe"]
NEG_AR = ["سيئ","ضعيف","غاضب","غير مقبول","مشكلة","تأخير","متأخر","رائحة","دوخة","مريض","غير آمن","خطر"]

POS_EN = ["good","great","excellent","thank","appreciate","well done","resolved","fixed"]
POS_AR = ["جيد","رائع","ممتاز","شكرا","تقدير","تم الحل","تم الإصلاح"]

def _lang(s: str) -> str:
    try:
        return detect(s)
    except:
        return "en"

def _softmax_stub(hit: bool, labels: list[str], pos_idx: int):
    base = [0.33]*len(labels)
    if hit:
        base = [0.05]*len(labels)
        base[pos_idx] = 0.9
    return dict(zip(labels, base))

def classify_rules(subject: str, body: str):
    text = f"{(subject or '').strip()} {(body or '').strip()}".lower()
    lang = _lang(text)

    # --- Topic ---
    topic_labels = ["safety","environment","working_conditions","traffic","service_quality","other"]
    topic = "other"
    if any(w in text for w in (SAFETY_AR if lang.startswith("ar") else SAFETY_EN)):
        topic = "safety"
    elif any(w in text for w in (ENV_AR if lang.startswith("ar") else ENV_EN)):
        topic = "environment"
    elif any(w in text for w in (TRAFFIC_AR if lang.startswith("ar") else TRAFFIC_EN)):
        topic = "traffic"
    elif any(w in text for w in (SERVICE_AR if lang.startswith("ar") else SERVICE_EN)):
        topic = "service_quality"
    topic_probs = _softmax_stub(topic != "other", topic_labels, topic_labels.index(topic))

    # --- Urgency ---
    urgent_terms = (SAFETY_AR + ENV_AR) if lang.startswith("ar") else (SAFETY_EN + ENV_EN)
    urgency_labels = ["non_urgent","urgent"]
    urgent = "urgent" if any(w in text for w in urgent_terms) else "non_urgent"
    urgency_probs = _softmax_stub(urgent == "urgent", urgency_labels, 1)

    # --- Sentiment ---
    neg_list = NEG_AR if lang.startswith("ar") else NEG_EN
    pos_list = POS_AR if lang.startswith("ar") else POS_EN
    sentiment_labels = ["negative","neutral","positive"]

    # base heuristic
    sentiment = "neutral"
    if any(w in text for w in neg_list):
        sentiment = "negative"
    elif any(w in text for w in pos_list):
        sentiment = "positive"

    # safety/env + urgent typically implies negative user experience
    if sentiment == "neutral" and urgent == "urgent" and topic in ("safety","environment"):
        sentiment = "negative"

    sentiment_probs = _softmax_stub(sentiment != "neutral",
                                    sentiment_labels,
                                    sentiment_labels.index(sentiment))

    return {
        "sentiment": sentiment,
        "sentiment_probs": sentiment_probs,
        "urgency": urgent,
        "urgency_probs": urgency_probs,
        "topic": topic,
        "topic_probs": topic_probs,
    }
