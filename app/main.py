from fastapi import FastAPI, Form
from app.schemas import EmailIn, PredictionOut
from app.rules import classify_rules

# Flip this to False to use the ML model
USE_RULES = False

if not USE_RULES:
    from app.model import predict as ml_predict

import yagmail   # <-- NEW

app = FastAPI(title="BMP Feedback Classifier (v1 - ML zero-shot + rules boost)")

@app.get("/")
def root():
    return {"ok": True, "version": "v1-ml" if not USE_RULES else "v0-rules"}

@app.post("/classify", response_model=PredictionOut)
def classify(email: EmailIn):
    if USE_RULES:
        return PredictionOut(**classify_rules(email.subject or "", email.body))
    else:
        return PredictionOut(**ml_predict(email.subject or "", email.body))


# -----------------------------------------------------------------------
# ✅ NEW ENDPOINT: classify AND send to your email
# -----------------------------------------------------------------------
@app.post("/classify_and_email", response_model=PredictionOut)
def classify_and_email(
    subject: str = Form(""),
    body: str = Form(...)
):
    # 1. Run your existing ML model
    if USE_RULES:
        result = classify_rules(subject or "", body)
    else:
        result = ml_predict(subject or "", body)

    prediction = PredictionOut(**result)

    # 2. Send Email
    sender = "your@gmail.com"          # <-- Replace
    app_password = "YOUR_APP_PASSWORD" # <-- Replace
    receiver = "your@gmail.com"        # <-- Replace

    yag = yagmail.SMTP(sender, app_password)

    yag.send(
        to=receiver,
        subject=f"New Stakeholder Feedback: {prediction.category}",
        contents=f"""
        Subject: {subject}
        Body: {body}

        --- Sentiment Classification ---
        Category: {prediction.category}
        Confidence: {prediction.confidence}
        Subcategories: {prediction.subcategories}
        """
    )

    return prediction
