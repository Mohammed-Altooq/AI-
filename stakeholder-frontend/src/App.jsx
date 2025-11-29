import { useEffect, useState } from "react";

const API_BASE = "http://localhost:8000";

const HELPER_MESSAGES = [
  "💬 Tell us how you feel about today's work or environment.",
  "🧯 Smelled gas or saw a safety hazard? Describe it so we can flag it.",
  "🌱 Noticed smoke, bad smell, or pollution around the site?",
  "🚗 Traffic, access, or parking problems near the project?",
  "🛠️ Working conditions, noise, or equipment issues you want to share?",
  "🤝 Your feedback helps keep everyone safer and the project running better.",
];

function ProbBar({ label, value }) {
  const pct = Math.round(value * 100);
  return (
    <div className="prob-row">
      <div className="prob-label">{label}</div>
      <div className="prob-bar">
        <div className="prob-bar-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="prob-value">{pct}%</div>
    </div>
  );
}

function Tag({ type, value }) {
  const iconByType = {
    topic: "📂",
    sentiment: "😊",
    urgency: "⚠️",
  };

  return (
    <span className="tag">
      <span className="tag-icon">{iconByType[type] || "🔹"}</span>
      <span className="tag-label">
        {type.charAt(0).toUpperCase() + type.slice(1)}:
      </span>
      <span className="tag-value">{value}</span>
    </span>
  );
}

export default function App() {
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [helperIndex, setHelperIndex] = useState(0);

  useEffect(() => {
    const id = setInterval(
      () => setHelperIndex((i) => (i + 1) % HELPER_MESSAGES.length),
      5000
    );
    return () => clearInterval(id);
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setResult(null);

    if (!body.trim()) {
      setError("Please enter a message body.");
      return;
    }

    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/classify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject, body }),
      });

      if (!res.ok) throw new Error(`Backend returned ${res.status}`);

      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setError("Could not reach the classifier. Is the backend running?");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSubject("");
    setBody("");
    setResult(null);
    setError("");
  };

  return (
    <div className="app-page">
      {/* 10-image industrial slideshow */}
      <div className="background-slideshow">
        <div className="bg-slide bg1" />
        <div className="bg-slide bg2" />
        <div className="bg-slide bg3" />
        <div className="bg-slide bg4" />
        <div className="bg-slide bg5" />
        <div className="bg-slide bg6" />
        <div className="bg-slide bg7" />
        <div className="bg-slide bg8" />
        <div className="bg-slide bg9" />
        <div className="bg-slide bg10" />
      </div>
      <div className="bg-overlay" />

      {/* App content */}
      <div className="app-root">
        <div className="app-shell">
          <header className="app-header">
            <div>
              <h1>Stakeholder Feedback Classifier</h1>
              <p>
                Classify any message in Arabic or English into{" "}
                <strong>topic</strong>, <strong>sentiment</strong> and{" "}
                <strong>urgency</strong>.
              </p>
            </div>
            <div className="helper">
              <span className="helper-title">Today&apos;s prompt</span>
              <span key={helperIndex} className="helper-text">
                {HELPER_MESSAGES[helperIndex]}
              </span>
            </div>
          </header>

          <main className="app-main">
            <section className="card">
              <h2>Message input</h2>
              <form onSubmit={handleSubmit} className="form">
                <div className="field-group">
                  <label htmlFor="subject">Subject (optional)</label>
                  <input
                    id="subject"
                    type="text"
                    value={subject}
                    onChange={(e) => setSubject(e.target.value)}
                    placeholder="Example: Strong smell near pump station"
                  />
                </div>

                <div className="field-group">
                  <label htmlFor="body">Message body</label>
                  <textarea
                    id="body"
                    value={body}
                    onChange={(e) => setBody(e.target.value)}
                    placeholder="Describe the feedback, complaint, or observation..."
                    rows={8}
                  />
                </div>

                {error && <div className="error-banner">{error}</div>}

                <div className="form-actions">
                  <button
                    type="button"
                    className="btn secondary"
                    onClick={handleReset}
                  >
                    Clear
                  </button>
                  <button
                    type="submit"
                    className="btn primary"
                    disabled={loading}
                  >
                    {loading ? "Classifying..." : "Classify message"}
                  </button>
                </div>
              </form>
            </section>

            <section className="card">
              <h2>Model output</h2>

              {loading && (
                <div className="status-row">
                  <div className="spinner" />
                  <span>Running the classifier…</span>
                </div>
              )}

              {!loading && !result && (
                <div className="empty-state">
                  <p>
                    Paste any email or feedback on the left to see the predicted
                    topic, sentiment and urgency here.
                  </p>
                </div>
              )}

              {!loading && result && (
                <>
                  <div className="tags-row">
                    <Tag type="topic" value={result.topic} />
                    <Tag type="sentiment" value={result.sentiment} />
                    <Tag type="urgency" value={result.urgency} />
                  </div>

                  <div className="results-grid">
                    <div>
                      <h3>Topic probabilities</h3>
                      <div className="prob-group">
                        {Object.entries(result.topic_probs).map(
                          ([label, val]) => (
                            <ProbBar key={label} label={label} value={val} />
                          )
                        )}
                      </div>
                    </div>

                    <div>
                      <h3>Sentiment probabilities</h3>
                      <div className="prob-group">
                        {Object.entries(result.sentiment_probs).map(
                          ([label, val]) => (
                            <ProbBar key={label} label={label} value={val} />
                          )
                        )}
                      </div>
                    </div>

                    <div>
                      <h3>Urgency probabilities</h3>
                      <div className="prob-group">
                        {Object.entries(result.urgency_probs).map(
                          ([label, val]) => (
                            <ProbBar key={label} label={label} value={val} />
                          )
                        )}
                      </div>
                    </div>
                  </div>
                </>
              )}
            </section>
          </main>
        </div>
      </div>
    </div>
  );
}
