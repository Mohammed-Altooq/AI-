from pydantic import BaseModel

class EmailIn(BaseModel):
    subject: str | None = ""
    body: str

class PredictionOut(BaseModel):
    sentiment: str
    sentiment_probs: dict
    urgency: str
    urgency_probs: dict
    topic: str
    topic_probs: dict
