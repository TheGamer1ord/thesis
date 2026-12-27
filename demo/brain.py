"""
The live brain for the judge demo.

Loads the saved net once. Each click of "Ask the model"
runs a real forward pass on ONE official test row.

These rows were NOT in training (official UNSW split).
We do not hide the family's name forever: after the net
speaks, "Check the notebook" shows the dataset label.

The ten sites are still pretend desks (row id % 10).
"""

import time

import numpy as np

from prepare_unsw import _fix_attack_names, _read, encode_with_saved_preprocess
from train_neural_net import predict_with_probs
from view_alerts import load_model
from folder_paths import DATA_FOLDER, RESULTS_FOLDER


FAMILIES = [
    "Exploits",
    "Normal",
    "DoS",
    "Generic",
    "Fuzzers",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
]


class Brain:
    def __init__(self):
        print("Loading the saved neural net for LIVE scoring.")
        self.preprocess, _logistic, self.net, self.device = load_model()
        test_csv = DATA_FOLDER / "UNSW_NB15_testing-set.csv"
        self.raw = _read(test_csv)
        self.raw = self.raw.copy()
        self.raw["attack_cat"] = _fix_attack_names(self.raw["attack_cat"])
        print("Encoding the official test file (this is not training).")
        self.x = encode_with_saved_preprocess(self.raw, self.preprocess)
        self.n_features = int(self.x.shape[1])
        self.queue = self._make_queue()
        self.k = 0
        self.last = None
        print("Ready. Test rows:", len(self.raw), " features:", self.n_features)
        print("Each Ask the model click will run the net on one row.")
        print("Look at this window. You will see P(benign) and P(attack).")

    def _make_queue(self):
        """Mix families so the talk is not 20 Generic rows in a row."""
        rng = np.random.default_rng()
        buckets = []
        for family in FAMILIES:
            idx = self.raw.index[self.raw["attack_cat"] == family].to_numpy().copy()
            if len(idx) == 0:
                continue
            rng.shuffle(idx)
            buckets.append(list(idx))
        queue = []
        still = True
        while still:
            still = False
            for bucket in buckets:
                if bucket:
                    queue.append(bucket.pop(0))
                    still = True
        return queue

    def status(self):
        weights = RESULTS_FOLDER / "small_ids_net.pt"
        return {
            "ok": True,
            "n_test": int(len(self.raw)),
            "n_features": self.n_features,
            "weights": str(weights.name),
            "split": "official UNSW-NB15 testing-set.csv (not used for training)",
        }

    def think(self):
        if self.k >= len(self.queue):
            self.k = 0
        idx = int(self.queue[self.k])
        self.k += 1
        row = self.raw.iloc[idx]
        row_id = int(row["id"]) if "id" in row.index else idx
        site = (row_id % 10) + 1

        start = time.perf_counter()
        pred, prob = predict_with_probs(self.net, self.device, self.x[idx : idx + 1])
        ms = (time.perf_counter() - start) * 1000.0
        pred = int(pred[0])
        p_attack = float(prob[0])
        p_benign = 1.0 - p_attack

        self.last = {
            "row_id": row_id,
            "site": site,
            "predicted": "ATTACK" if pred == 1 else "OK",
            "p_attack": p_attack,
            "p_benign": p_benign,
            "ms": round(ms, 2),
            "n_features": self.n_features,
            "proto": str(row["proto"]),
            "service": str(row["service"]),
            "state": str(row["state"]),
            "dur": float(row["dur"]),
            "spkts": int(row["spkts"]),
            "dpkts": int(row["dpkts"]),
            "sbytes": int(row["sbytes"]),
            "dbytes": int(row["dbytes"]),
            "rate": float(row["rate"]),
            "family": str(row["attack_cat"]),
            "true_label": "attack" if int(row["label"]) == 1 else "benign",
        }

        print("", flush=True)
        print("==================================================", flush=True)
        print("  THE NET JUST RAN   (official test row, not training)", flush=True)
        print("  row", row_id, "  pretend site", site, flush=True)
        print("  %d numbers went in  ->  2 numbers came out" % self.n_features, flush=True)
        print("  P(benign) = %.4f" % p_benign, flush=True)
        print("  P(attack) = %.4f" % p_attack, flush=True)
        print("  decision  =", self.last["predicted"], flush=True)
        print("  forward pass %.1f ms" % ms, flush=True)
        print("  dataset answer is HIDDEN until Check the notebook", flush=True)
        print("==================================================", flush=True)

        public = dict(self.last)
        public.pop("family")
        public.pop("true_label")
        public["label_hidden"] = True
        return public

    def check(self):
        if self.last is None:
            return {"ok": False, "error": "Ask the model first."}
        predicted_attack = self.last["predicted"] == "ATTACK"
        true_attack = self.last["true_label"] == "attack"
        if predicted_attack and true_attack:
            verdict = "MATCH"
        elif predicted_attack and not true_attack:
            verdict = "FALSE ALARM"
        elif (not predicted_attack) and true_attack:
            verdict = "MISS"
        else:
            verdict = "MATCH"

        print("", flush=True)
        print("  notebook says:", self.last["true_label"], "/", self.last["family"], flush=True)
        print("  verdict:", verdict, flush=True)
        print("", flush=True)

        return {
            "ok": True,
            "row_id": self.last["row_id"],
            "site": self.last["site"],
            "family": self.last["family"],
            "true_label": self.last["true_label"],
            "predicted": self.last["predicted"],
            "verdict": verdict,
        }
