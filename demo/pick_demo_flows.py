"""
Pick a short list of test rows for the live demo.

We do not play all 82,332 rows. That would be a boring talk.
We pick a few clear examples from the big families, then
mix them so the room sees attacks and normal traffic.

The 10 "sites" are pretend desks. The official UNSW files
have no IP address, so we just do:  row id % 10.
"""

import pandas as pd

from prepare_unsw import _fix_attack_names


# family, how many rows, want the net to be right
# (we pick high-confidence matches so the talk is easy to follow)
RECIPE = [
    ("Exploits", 10),
    ("DoS", 5),
    ("Generic", 5),
    ("Fuzzers", 4),
    ("Reconnaissance", 4),
    ("Normal", 10),
]

# show one of these, then the next, so it is not 10 exploits in a row
MIX_ORDER = [
    "Exploits",
    "Normal",
    "DoS",
    "Generic",
    "Fuzzers",
    "Reconnaissance",
]


def pick_demo_flows_fast(frame, preprocess, net, device):
    """
    Score only a small slice, not all 82,332 rows.
    Used for the USB short mix. Live Ask-the-model uses Brain.
    """
    from prepare_unsw import encode_with_saved_preprocess
    from train_neural_net import predict_with_probs

    work = frame.copy()
    work["attack_cat"] = _fix_attack_names(work["attack_cat"])
    pieces = []
    for family, how_many in RECIPE:
        group = work[work["attack_cat"] == family]
        pieces.append(group.head(how_many * 5))
    slice_df = pd.concat(pieces)
    x = encode_with_saved_preprocess(slice_df, preprocess)
    labels, probs = predict_with_probs(net, device, x)
    return pick_demo_flows(slice_df.reset_index(drop=True), labels, probs)


def pick_demo_flows(frame, predictions, probs):
    work = frame.copy()
    work["predicted"] = predictions
    work["attack_prob"] = probs
    work["attack_cat"] = _fix_attack_names(work["attack_cat"])

    buckets = {}
    for family, how_many in RECIPE:
        group = work[work["attack_cat"] == family]
        if family == "Normal":
            group = group[(group["predicted"] == 0) & (group["label"] == 0)]
            group = group.sort_values("attack_prob", ascending=True)
        else:
            group = group[(group["predicted"] == 1) & (group["label"] == 1)]
            group = group.sort_values("attack_prob", ascending=False)
        buckets[family] = group.head(how_many)

    mixed_rows = []
    used = {family: 0 for family, _how_many in RECIPE}
    still_going = True
    while still_going:
        still_going = False
        for family in MIX_ORDER:
            chunk = buckets.get(family)
            if chunk is None:
                continue
            i = used[family]
            if i < len(chunk):
                mixed_rows.append(chunk.iloc[i])
                used[family] = i + 1
                still_going = True

    flows = []
    for row in mixed_rows:
        row_id = int(row["id"]) if "id" in row.index else int(row.name)
        site = (row_id % 10) + 1
        is_attack = int(row["predicted"]) == 1
        flows.append(
            {
                "row_id": row_id,
                "site": site,
                "predicted": "ATTACK" if is_attack else "OK",
                "attack_prob": float(row["attack_prob"]),
                "family": str(row["attack_cat"]),
                "true_label": "attack" if int(row["label"]) == 1 else "benign",
                "proto": str(row["proto"]),
                "service": str(row["service"]),
                "state": str(row["state"]),
                "dur": float(row["dur"]),
                "spkts": int(row["spkts"]),
                "dpkts": int(row["dpkts"]),
                "sbytes": int(row["sbytes"]),
                "dbytes": int(row["dbytes"]),
                "rate": float(row["rate"]),
            }
        )
    return flows
