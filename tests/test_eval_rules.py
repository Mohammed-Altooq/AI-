import csv
from app.rules import classify_rules

def test_rules_on_sample():
    with open("data/sample_emails.csv", newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        correct = 0; n = 0
        for row in reader:
            n += 1
            p = classify_rules(row["subject"], row["body"])
            if p["topic"] == row["expected_topic"]: correct += 1
        assert correct >= n//2  # toy set should pass at least half
