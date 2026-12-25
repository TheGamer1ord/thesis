"""
Alert view for the centralized detector.

Called after:  run_centralized.py has saved the model
Reads:         results/small_ids_net.pt
               results/preprocess.joblib
               results/logistic_regression.joblib  (only to explain *why*)
               data/UNSW_NB15_testing-set.csv
Writes:        results/alerts.html
               results/alerts.csv

What this page can honestly show
--------------------------------
  - whether the neural net called the flow an attack
  - how sure it was (attack probability)
  - how the flow looked: protocol, service, state, bytes, rate
  - the dataset's attack family (Generic, DoS, ...). That name was
    NOT given to the model. It is printed so you can see what kind of
    attack the row actually was.

What this page cannot show
--------------------------
  - a source IP or a destination IP. The official UNSW-NB15 train/test
    files do not have those columns.
  - a live packet capture. The model was trained on Argus/Bro flow
    records, not on raw pcap.

Run from the thesis folder:

    .venv\\Scripts\\activate
    python centralized\\view_alerts.py
"""

import html
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from folder_paths import CODE_FOLDER, DATA_FOLDER, RESULTS_FOLDER

sys.path.insert(0, str(CODE_FOLDER))

from ids_net import SmallIDSNet
from prepare_unsw import _fix_attack_names, _read, encode_with_saved_preprocess
from train_neural_net import predict_with_probs


# Short notes for the demo. These are the usual meanings in UNSW-NB15,
# not something the neural net outputs.
FAMILY_NOTE = {
    "Normal": "Dataset label is ordinary traffic.",
    "Generic": "Usually a known payload / signature-style attack in this set.",
    "Exploits": "An attempt to abuse a hole in a service.",
    "Fuzzers": "Broken or random input sent to make a program crash.",
    "DoS": "Traffic meant to tie up the target (flood / resource soak).",
    "Reconnaissance": "Scanning or probing before a later attack.",
    "Analysis": "Traffic used to inspect a host or a protocol.",
    "Backdoor": "Looks like a hidden way back into a machine.",
    "Shellcode": "Payload that tries to run a shell on the target.",
    "Worms": "Self-spreading attack traffic. Rare in the test file.",
}


def load_model():
    preprocess = joblib.load(RESULTS_FOLDER / "preprocess.joblib")
    logistic = joblib.load(RESULTS_FOLDER / "logistic_regression.joblib")
    input_dim = len(preprocess["numeric_columns"]) + len(preprocess["category_columns"])
    device = torch.device("cpu")
    net = SmallIDSNet(input_dim)
    net.load_state_dict(torch.load(RESULTS_FOLDER / "small_ids_net.pt", map_location=device))
    net.to(device)
    net.eval()
    return preprocess, logistic, net, device


def feature_names(preprocess):
    return list(preprocess["numeric_columns"]) + list(preprocess["category_columns"])


def why_logistic_flagged(logistic, x_row, names, k=3):
    """
    Logistic regression is linear, so coef * value is a simple
    'what pushed this row toward attack' list. The neural net is
    the detector. This list is only an explanation aid.
    """
    coef = np.asarray(logistic.coef_[0], dtype=np.float64)
    values = np.asarray(x_row, dtype=np.float64)
    push = coef * values
    order = np.argsort(push)[::-1]
    out = []
    for index in order:
        if push[index] <= 0:
            break
        out.append((names[index], float(push[index])))
        if len(out) >= k:
            break
    return out


def origin_line(row):
    proto = str(row.get("proto", "?"))
    service = str(row.get("service", "?"))
    state = str(row.get("state", "?"))
    family = str(row.get("attack_cat", "unknown")).strip()
    if family.lower() == "normal":
        start = "Dataset label: this row is normal traffic."
    else:
        start = f"Dataset label: this row belongs to the {family} family."
    service_bit = "no named application service" if service in {"-", "nan", ""} else f"service '{service}'"
    return (
        f"{start} The flow used {proto}, {service_bit}, connection state {state}. "
        + FAMILY_NOTE.get(family, "")
    )


def pick_alerts(frame, predictions, probs, x_matrix, logistic, names, per_family=3):
    """Keep a few attacks from each family so the page is not 45,000 rows."""
    work = frame.copy()
    work["predicted"] = predictions
    work["attack_prob"] = probs
    work["attack_cat"] = _fix_attack_names(work["attack_cat"])
    flagged = work[work["predicted"] == 1].copy()

    parts = []
    for family, group in flagged.groupby("attack_cat"):
        take = min(per_family, len(group))
        parts.append(group.sort_values("attack_prob", ascending=False).head(take))
    sample = pd.concat(parts).sort_values("attack_prob", ascending=False)

    alerts = []
    for idx, row in sample.iterrows():
        x_row = x_matrix[work.index.get_loc(idx)]
        alerts.append(
            {
                "row_id": int(row.get("id", idx)),
                "predicted": "ATTACK",
                "attack_prob": float(row["attack_prob"]),
                "true_label": "attack" if int(row["label"]) == 1 else "benign",
                "family": str(row["attack_cat"]),
                "proto": str(row["proto"]),
                "service": str(row["service"]),
                "state": str(row["state"]),
                "dur": float(row["dur"]),
                "spkts": int(row["spkts"]),
                "dpkts": int(row["dpkts"]),
                "sbytes": int(row["sbytes"]),
                "dbytes": int(row["dbytes"]),
                "rate": float(row["rate"]),
                "sttl": int(row["sttl"]),
                "origin": origin_line(row),
                "why": why_logistic_flagged(logistic, x_row, names),
            }
        )
    return alerts, int((predictions == 1).sum()), int(len(predictions))


def write_csv(alerts, path):
    rows = []
    for alert in alerts:
        rows.append(
            {
                "row_id": alert["row_id"],
                "detector": alert["predicted"],
                "attack_probability": round(alert["attack_prob"], 4),
                "dataset_label": alert["true_label"],
                "attack_family": alert["family"],
                "proto": alert["proto"],
                "service": alert["service"],
                "state": alert["state"],
                "origin": alert["origin"],
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_html(alerts, n_flagged, n_total, path):
    cards = []
    for alert in alerts:
        match = "matches dataset" if alert["true_label"] == "attack" else "FALSE ALARM (dataset says benign)"
        why_items = "".join(
            f"<li>{html.escape(name)} (push {value:.3f})</li>" for name, value in alert["why"]
        ) or "<li>no strong linear push recorded</li>"
        cards.append(
            f"""
            <article class="card">
              <div class="banner">ATTACK DETECTED &nbsp;·&nbsp; {alert['attack_prob']*100:.1f}% sure</div>
              <p class="match">{html.escape(match)}</p>
              <h2>How this flow looked</h2>
              <table>
                <tr><th>Protocol</th><td>{html.escape(alert['proto'])}</td></tr>
                <tr><th>Service</th><td>{html.escape(alert['service'])}</td></tr>
                <tr><th>State</th><td>{html.escape(alert['state'])}</td></tr>
                <tr><th>Duration</th><td>{alert['dur']:.6f} s</td></tr>
                <tr><th>Packets (src → dst)</th><td>{alert['spkts']} → {alert['dpkts']}</td></tr>
                <tr><th>Bytes (src → dst)</th><td>{alert['sbytes']} → {alert['dbytes']}</td></tr>
                <tr><th>Rate</th><td>{alert['rate']:.2f}</td></tr>
                <tr><th>Source TTL</th><td>{alert['sttl']}</td></tr>
                <tr><th>Row id in test file</th><td>{alert['row_id']}</td></tr>
              </table>
              <h2>Where it sits in the dataset</h2>
              <p class="origin">{html.escape(alert['origin'])}</p>
              <p class="family">Attack family (dataset label, not predicted): <b>{html.escape(alert['family'])}</b></p>
              <h2>What pushed a linear model the same way</h2>
              <ul>{why_items}</ul>
            </article>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>IDS alert view (stage 1)</title>
  <style>
    body {{ font-family: Georgia, "Times New Roman", serif; background: #f3f1ea; color: #222; margin: 0; }}
    header {{ background: #3b1f1f; color: #f3f1ea; padding: 18px 28px; }}
    header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
    header p {{ margin: 0; font-size: 14px; max-width: 820px; line-height: 1.4; }}
    main {{ padding: 18px 28px 40px; }}
    .note {{ background: #fff6d6; border: 1px solid #e0c36a; padding: 10px 14px; margin-bottom: 18px; }}
    .card {{ background: white; border: 1px solid #d8d2c4; margin-bottom: 16px; }}
    .banner {{ background: #a11; color: white; font-weight: bold; padding: 8px 12px; letter-spacing: 0.3px; }}
    .card h2 {{ font-size: 15px; margin: 12px 12px 4px; }}
    .card p, .card ul, .card table {{ margin: 0 12px 12px; font-size: 14px; }}
    .match {{ color: #444; font-style: italic; }}
    .origin {{ line-height: 1.45; }}
    table {{ border-collapse: collapse; }}
    th {{ text-align: left; padding-right: 18px; color: #555; font-weight: normal; }}
    td {{ padding: 2px 0; }}
  </style>
</head>
<body>
  <header>
    <h1>Centralized detector — sample alerts</h1>
    <p>
      Neural net on the official UNSW-NB15 test file.
      Flagged {n_flagged:,} of {n_total:,} flows as attacks.
      This page shows a few of those alerts, not the whole file.
    </p>
  </header>
  <main>
    <div class="note">
      The detector only answers attack vs benign. It does not output an IP address.
      The official CSV files have no source or destination IP. The family name
      (DoS, Exploits, …) comes from the dataset label so you can see what the
      row actually was.
    </div>
    {''.join(cards)}
  </main>
</body>
</html>
"""
    path.write_text(page, encoding="utf-8")


def main():
    weights_path = RESULTS_FOLDER / "small_ids_net.pt"
    if not weights_path.exists():
        print("No trained model yet. Run this first:")
        print("  python centralized\\run_centralized.py")
        raise SystemExit(1)

    print("Loading the saved neural net and the test file.")
    preprocess, logistic, net, device = load_model()
    test_path = DATA_FOLDER / "UNSW_NB15_testing-set.csv"
    raw = _read(test_path)
    x_test = encode_with_saved_preprocess(raw, preprocess)
    labels, probs = predict_with_probs(net, device, x_test)
    names = feature_names(preprocess)

    alerts, n_flagged, n_total = pick_alerts(raw, labels, probs, x_test, logistic, names)
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    html_path = RESULTS_FOLDER / "alerts.html"
    csv_path = RESULTS_FOLDER / "alerts.csv"
    write_html(alerts, n_flagged, n_total, html_path)
    write_csv(alerts, csv_path)

    print(f"Flagged {n_flagged} of {n_total} test flows as attacks.")
    print(f"Wrote {len(alerts)} sample alerts to:")
    print(f"  {html_path}")
    print(f"  {csv_path}")
    print()
    print("Open the HTML file in a browser. First few alerts:")
    for alert in alerts[:5]:
        print(
            f"  [{alert['predicted']}] {alert['attack_prob']*100:.1f}%  "
            f"{alert['family']:15}  {alert['proto']}/{alert['service']}  "
            f"state={alert['state']}"
        )


if __name__ == "__main__":
    main()
