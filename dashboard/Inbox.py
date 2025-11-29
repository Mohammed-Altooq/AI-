import streamlit as st
import requests

st.set_page_config(page_title="Feedback Inbox", layout="wide")

st.title("Stakeholder Feedback Classifier")

subject = st.text_input("Subject")
body = st.text_area("Email Body", height=200)

if st.button("Classify"):
    payload = {"subject": subject, "body": body}
    r = requests.post("http://127.0.0.1:8000/classify", json=payload)
    if r.status_code == 200:
        res = r.json()
        st.subheader("Prediction")
        st.write(f"**Sentiment**: {res['sentiment']}")
        st.write(f"**Urgency**: {res['urgency']}")
        st.write(f"**Topic**: {res['topic']}")

        st.subheader("Probabilities")
        st.json({
            "sentiment_probs": res["sentiment_probs"],
            "urgency_probs": res["urgency_probs"],
            "topic_probs": res["topic_probs"]
        })
    else:
        st.error("API error. Is server running?")
