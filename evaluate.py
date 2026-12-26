"""Evaluate a CSV with columns text,label. Labels: 0/1/2 or Persian class names."""
import argparse
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from inference import PersianSentiment

ID_TO_LABEL = {0: "منفی", 1: "مثبت", 2: "خنثی"}

def normalize(value):
    value = str(value).strip()
    return ID_TO_LABEL[int(value)] if value in {"0", "1", "2"} else value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    args = parser.parse_args()
    data = pd.read_csv(args.csv_path)
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("CSV must contain text and label columns.")
    model = PersianSentiment()
    truth = [normalize(x) for x in data["label"]]
    pred = [model.predict(x) for x in data["text"]]
    print("Accuracy:", accuracy_score(truth, pred))
    print("Macro F1:", f1_score(truth, pred, average="macro"))
    print(classification_report(truth, pred, labels=["منفی", "مثبت", "خنثی"], zero_division=0))

if __name__ == "__main__":
    main()
