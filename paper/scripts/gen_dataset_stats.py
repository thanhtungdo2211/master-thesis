#!/usr/bin/env python3
"""Dataset statistics for the FJCAI 2027 paper (camera structure of RSTPReid and ICFG-PEDES).

    cd /home/tung/code/master-thesis && .venv/bin/python paper/scripts/gen_dataset_stats.py

Reads the annotation files in data/ with the training code's own loader (experiments/clip_lora_fedavg,
which also drops the two conflicting ICFG-PEDES entries) and the IID partitions the runs saved
(data/runs/*/partition.json). Writes paper/generated/fjcai/dataset_stats.json, which gen_tables.py
turns into macros, so the paper's dataset numbers are reproducible. The analysis follows
research/weekly-reports/2026-08-27-week-11-partition.md and 2026-11-25-week-15.md.
"""
import json
import os
import sys
from collections import Counter, defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments"))
from clip_lora_fedavg.data import load_annotations  # noqa: E402

DATASETS = {  # key -> (loader name, data folder, run whose IID partition.json is used)
    "Rstp": ("rstpreid", "RSTPReid", "B3_iid_lora4"),
    "Icfg": ("icfgpedes", "ICFG-PEDES", "I3_iid15_lora4"),
}
# Camera groups found in the week-11/15 containment analysis: identities rarely cross between them.
GROUP_A = {1, 3, 5, 7, 14, 15}
GROUP_B = {2, 6, 8, 10, 11, 12, 13}
N_SMALL = 7  # the cameras with the fewest training images

out = {}
for key, (name, folder, iid_run) in DATASETS.items():
    splits = load_annotations(os.path.join(REPO, "data", folder), name)
    train, test = splits["train"], splits["test"]
    cams_train = Counter(it["cam_id"] for it in train)
    cams_test = Counter(it["cam_id"] for it in test)
    assert sorted(cams_train) == sorted(cams_test) == list(range(1, 16)), (key, cams_train, cams_test)

    cams_of_id = defaultdict(set)
    for it in train:
        cams_of_id[it["pid"]].add(it["cam_id"])
    in_a = {p for p, c in cams_of_id.items() if c & GROUP_A}
    in_b = {p for p, c in cams_of_id.items() if c & GROUP_B}

    small = sorted(sorted(cams_train, key=lambda c: (cams_train[c], c))[:N_SMALL])
    with open(os.path.join(REPO, "data", "runs", iid_run, "partition.json")) as f:
        iid = json.load(f)
    assert sum(len(v) for v in iid.values()) == len(train), (key, "IID partition does not cover the train split")
    cams_per_iid_client = [len({train[i]["cam_id"] for i in idx}) for idx in iid.values()]

    out[key] = {
        "n_cameras_train": len(cams_train), "n_cameras_test": len(cams_test),
        "train_images": len(train), "test_images": len(test),
        "mean_cameras_per_identity": sum(len(c) for c in cams_of_id.values()) / len(cams_of_id),
        "identities_in_both_groups_pct": 100 * len(in_a & in_b) / len(cams_of_id),
        "group_a": sorted(GROUP_A), "group_b": sorted(GROUP_B),
        "small_cameras": small,
        "small_train_pct": 100 * sum(cams_train[c] for c in small) / len(train),
        "small_test_pct": 100 * sum(cams_test[c] for c in small) / len(test),
        "iid_clients": len(iid),
        "iid_cameras_per_client_min": min(cams_per_iid_client),
        "train_share_pct": {c: 100 * cams_train[c] / len(train) for c in sorted(cams_train)},
        "test_share_pct": {c: 100 * cams_test[c] / len(test) for c in sorted(cams_test)},
    }

path = os.path.join(REPO, "paper", "generated", "fjcai", "dataset_stats.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
for key, d in out.items():
    print(key, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()
                if k not in ("train_share_pct", "test_share_pct")})
print("->", path)
