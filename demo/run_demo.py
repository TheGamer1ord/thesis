"""
Live demo for the talk.

This does NOT sniff wifi.

Default: load the saved net, open a page, and each
"Ask the model" click runs a real forward pass on one
official test row. The dataset answer stays hidden until
"Check the notebook". Watch this black window too.

    python demo\run_demo.py

USB copy only (frozen page, net does not run):

    python demo\run_demo.py noserver
"""

import json
import sys
from pathlib import Path
from urllib.parse import urlparse

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

DEMO_FOLDER = Path(__file__).resolve().parent
THESIS_FOLDER = DEMO_FOLDER.parent
sys.path.insert(0, str(THESIS_FOLDER / "centralized"))
sys.path.insert(0, str(DEMO_FOLDER))

from folder_paths import DATA_FOLDER, RESULTS_FOLDER
from pick_demo_flows import pick_demo_flows_fast
from prepare_unsw import _read
from view_alerts import load_model
from write_demo_page import write_demo_page
from brain import Brain


def load_poison_csv():
    """
    Optional. After the federated experiment, put a csv here:

        results/federated/hidden_class_f1.csv

    columns: round,clean_fedavg,poison30_fedavg,poison30_filter
    """
    path = RESULTS_FOLDER / "federated" / "hidden_class_f1.csv"
    if not path.exists():
        return []
    import pandas as pd

    frame = pd.read_csv(path)
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "round": int(row["round"]),
                "clean_fedavg": float(row["clean_fedavg"]),
                "poison30_fedavg": float(row["poison30_fedavg"]),
                "poison30_filter": float(row["poison30_filter"]),
            }
        )
    return rows


def build_page():
    weights = RESULTS_FOLDER / "small_ids_net.pt"
    test_csv = DATA_FOLDER / "UNSW_NB15_testing-set.csv"
    if not weights.exists():
        print("No trained model yet. Run this first:")
        print("  python centralized\\run_centralized.py")
        raise SystemExit(1)
    if not test_csv.exists():
        print("No test csv. Run this first:")
        print("  python centralized\\run_centralized.py")
        raise SystemExit(1)

    print("Building the USB short mix (easy examples).")
    preprocess, _logistic, net, device = load_model()
    raw = _read(test_csv)
    flows = pick_demo_flows_fast(raw, preprocess, net, device)
    poison = load_poison_csv()

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    html_path = RESULTS_FOLDER / "demo.html"
    write_demo_page(flows, poison, html_path)
    print("Wrote", html_path)
    print("  flows in the short mix:", len(flows))
    if poison:
        print("  poison chart: yes (", len(poison), "rounds )")
    else:
        print("  poison chart: empty (federated csv not there yet)")
    return html_path


def serve(html_path):
    import http.server
    import webbrowser

    print()
    print("Now loading the SAME net for live Ask-the-model clicks.")
    brain = Brain()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(THESIS_FOLDER), **kwargs)

        def log_message(self, fmt, *args):
            if self.path.startswith("/api/"):
                super().log_message(fmt, *args)

        def _json(self, payload, code=200):
            blob = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/status":
                self._json(brain.status())
                return
            if path == "/api/think":
                self._json(brain.think())
                return
            if path == "/api/check":
                self._json(brain.check())
                return
            super().do_GET()

    port = 8765
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://127.0.0.1:%d/results/demo.html" % port
    print()
    print("Open this if the browser does not pop up:")
    print(" ", url)
    print("Leave this window open. Ctrl+C to stop.")
    print("USB backup (frozen, net does not run):", html_path)
    print()
    print("FOR THE JUDGE: press Ask the model, then Check the notebook.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


def main():
    html_path = build_page()
    if len(sys.argv) > 1 and sys.argv[1] == "noserver":
        print("noserver: frozen html only. The net will not run.")
        return
    serve(html_path)


if __name__ == "__main__":
    main()
