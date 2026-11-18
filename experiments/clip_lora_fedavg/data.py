"""RSTPReid / ICFG-PEDES / CUHK-PEDES loading, federated partitioning, and
Dataset classes for train/eval."""

import json
import os
import re
from collections import defaultdict

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# CLIP normalization stats
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# dataset -> (candidate annotation filenames, image-path field). Images always live
# under <root>/imgs/<image-path>. The split comes from the "split" field only: the
# imgs/train and imgs/test folders of ICFG-PEDES are MSMT17's, not ICFG's split.
DATASETS = {
    "rstpreid": (["data_captions.json"], "img_path"),
    "icfgpedes": (["ICFG-PEDES.json", "ICFG_PEDES.json"], "file_path"),
    "cuhkpedes": (["reid_raw.json"], "file_path"),
}

# CUHK-PEDES top-level image folder -> source re-id dataset. cam_a/cam_b are VIPeR's
# two cameras (632 identities in total, as in VIPeR); *_query use the CUHK-SYSU
# (SSM) p####_s#### naming and are SSM's own folders, not CUHK-PEDES splits.
CUHK_SOURCES = {
    "CUHK01": "CUHK01",
    "CUHK03": "CUHK03",
    "Market": "Market",
    "cam_a": "VIPeR",
    "cam_b": "VIPeR",
    "train_query": "SSM",
    "test_query": "SSM",
}

# ICFG-PEDES keeps MSMT17 filenames: pid_idx_cam_{day}{time}_frame_k[_ex].jpg
ICFG_TIME_RE = re.compile(r"^\d+_\d+_\d+_(\d{4})(morning|noon|afternoon)_")


# ---------------------------------------------------------------- annotations
def load_annotations(root, dataset="rstpreid"):
    """Return dict split -> list of {img_path, pid, captions, cam_id, source, time}.

    cam_id is -1 where the filename carries no comparable camera id (all of
    CUHK-PEDES: its sources number cameras independently). source is set for
    CUHK-PEDES only, time ("morning"/"noon"/"afternoon") for ICFG-PEDES only.
    Images annotated with more than one identity are dropped (ICFG-PEDES has one).
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    names, path_key = DATASETS[dataset]
    ann_path = next(
        (os.path.join(root, n) for n in names if os.path.exists(os.path.join(root, n))),
        None,
    )
    if ann_path is None:
        raise FileNotFoundError(
            f"None of {names} found in {root}. Check --root/--dataset: the folder "
            f"must contain imgs/ and the {dataset} annotation file"
        )
    with open(ann_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    pids_of = defaultdict(set)
    for entry in raw:
        pids_of[entry[path_key]].add(int(entry["id"]))
    conflicting = {p for p, s in pids_of.items() if len(s) > 1}
    if conflicting:
        print(
            f"[data] dropping {len(conflicting)} image(s) annotated with >1 identity: "
            f"{sorted(conflicting)[:3]}"
        )

    splits = defaultdict(list)
    for entry in raw:
        img_path = entry[path_key]
        if img_path in conflicting:
            continue
        item = {
            "img_path": img_path,
            "pid": int(entry["id"]),
            "captions": entry["captions"],
            "cam_id": -1 if dataset == "cuhkpedes" else parse_camera_id(img_path),
            "source": None,
            "time": None,
        }
        if dataset == "cuhkpedes":
            item["source"] = CUHK_SOURCES.get(img_path.split("/")[0])
        elif dataset == "icfgpedes":
            m = ICFG_TIME_RE.match(os.path.basename(img_path))
            item["time"] = m.group(2) if m else None
        splits[entry["split"]].append(item)

    for k in splits:
        splits[k].sort(key=lambda x: x["img_path"])
    return dict(splits)


def parse_camera_id(img_path):
    """Extract the camera id from a filename.

    RSTPReid uses the Market-1501 format: pid_c{camid}_seq.jpg
    Fallback: MSMT17-style pid_xxx_camid_...
    Returns -1 if it cannot be parsed.
    """
    name = os.path.basename(img_path)
    m = re.search(r"_c(\d+)", name)
    if m:
        return int(m.group(1))
    parts = name.split("_")
    if len(parts) >= 3 and parts[2].isdigit():
        return int(parts[2])
    return -1


# ---------------------------------------------------------------- partitions
def build_partition(train_items, strategy, num_clients, alpha, seed):
    """Return dict {client_id(str): [index into train_items]}.

    Strategies: "camera" (one client per camera, feature skew), "source" (one
    client per source re-id dataset, CUHK-PEDES only: disjoint identities +
    domain skew), "time" (one client per time of day, ICFG-PEDES only: ~disjoint
    identities + lighting skew, client sizes within 1.4x), "iid" (random equal split), "dirichlet"
    (pid/label skew), "centralized" (one client with everything = non-FL
    reference run).
    """
    rng = np.random.RandomState(seed)
    n = len(train_items)

    if strategy == "centralized":
        # Non-FL baseline: a single "client" holding the whole training set.
        # FedAvg over one state dict is the identity, so each round is just one
        # more pass over all the data -> rounds x local_epochs = total epochs.
        return {"0": list(range(n))}

    if strategy in ("camera", "source", "time"):
        key, missing = {
            "camera": ("cam_id", -1),
            "source": ("source", None),
            "time": ("time", None),
        }[strategy]
        buckets = defaultdict(list)
        for i, it in enumerate(train_items):
            buckets[it[key]].append(i)
        if missing in buckets:
            raise ValueError(
                f"{len(buckets[missing])} training images have no {key}, so the "
                f"'{strategy}' partition is undefined for this dataset (camera: "
                "rstpreid/icfgpedes, source: cuhkpedes, time: icfgpedes). Use "
                "another strategy or --partition_file."
            )
        return {str(k): idxs for k, idxs in sorted(buckets.items())}

    if strategy == "iid":
        perm = rng.permutation(n)
        chunks = np.array_split(perm, num_clients)
        return {str(c): chunk.tolist() for c, chunk in enumerate(chunks)}

    if strategy == "dirichlet":
        # Label (pid) skew
        pid_to_idx = defaultdict(list)
        for i, it in enumerate(train_items):
            pid_to_idx[it["pid"]].append(i)
        pids = sorted(pid_to_idx.keys())
        rng.shuffle(pids)
        client_idx = [[] for _ in range(num_clients)]
        for pid in pids:
            p = rng.dirichlet(np.repeat(alpha, num_clients))
            idxs = pid_to_idx[pid]
            rng.shuffle(idxs)
            cuts = (np.cumsum(p) * len(idxs)).astype(int)[:-1]
            for c, part in enumerate(np.split(np.array(idxs), cuts)):
                client_idx[c].extend(part.tolist())
        return {str(c): sorted(v) for c, v in enumerate(client_idx) if len(v) > 0}

    raise ValueError(f"Unknown partition strategy: {strategy}")


def partition_stats(partition, train_items):
    """Compute partition statistics for logging. Returns (per-client rows, summary dict)."""
    rows = []
    for cid, idxs in partition.items():
        pids = {train_items[i]["pid"] for i in idxs}
        rows.append(
            {
                "client": cid,
                "n_images": len(idxs),
                "n_ids": len(pids),
                "n_captions": sum(len(train_items[i]["captions"]) for i in idxs),
            }
        )
    counts = np.array([r["n_images"] for r in rows], dtype=float)
    cv = counts.std() / counts.mean() if counts.mean() > 0 else 0.0

    # Average pairwise identity overlap (Jaccard) between clients
    pid_sets = [{train_items[i]["pid"] for i in idxs} for idxs in partition.values()]
    jac = []
    for a in range(len(pid_sets)):
        for b in range(a + 1, len(pid_sets)):
            u = len(pid_sets[a] | pid_sets[b])
            if u:
                jac.append(len(pid_sets[a] & pid_sets[b]) / u)
    summary = {
        "n_clients": len(rows),
        "images_min": int(counts.min()),
        "images_max": int(counts.max()),
        "images_mean": float(counts.mean()),
        "cv_images": float(cv),
        "mean_pairwise_jaccard_pid": float(np.mean(jac)) if jac else 0.0,
    }
    return rows, summary


# ---------------------------------------------------------------- transforms
def build_transforms(img_h, img_w, is_train):
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(
                    (img_h, img_w), interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(0.5),
                transforms.Pad(10),
                transforms.RandomCrop((img_h, img_w)),
                transforms.ToTensor(),
                transforms.Normalize(CLIP_MEAN, CLIP_STD),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), value=0.0),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(
                (img_h, img_w), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


# ---------------------------------------------------------------- datasets
class TrainPairDataset(Dataset):
    """Each sample = (image, 1 caption, pid).

    One sample per caption: RSTPReid and CUHK-PEDES have ~2 captions per image,
    ICFG-PEDES 1, so #samples = #captions held by this client.
    Note: SDM only uses the relation pid_i == pid_j, so pids do NOT need to be
    remapped to a local index. Remapping would only matter for an ID-classification loss.
    """

    def __init__(self, items, indices, root, transform, tokenizer, text_len):
        self.root = root
        self.transform = transform
        self.tokenizer = tokenizer
        self.text_len = text_len
        self.samples = []
        for i in indices:
            it = items[i]
            for ci in range(len(it["captions"])):
                self.samples.append((i, ci))
        self.items = items

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, k):
        i, ci = self.samples[k]
        it = self.items[i]
        img = Image.open(os.path.join(self.root, "imgs", it["img_path"])).convert("RGB")
        img = self.transform(img)
        tok = self.tokenizer(
            it["captions"][ci],
            padding="max_length",
            truncation=True,
            max_length=self.text_len,
            return_tensors="pt",
        )
        return {
            "pixel_values": img,
            "input_ids": tok["input_ids"][0],
            "attention_mask": tok["attention_mask"][0],
            "pid": it["pid"],
        }


class EvalImageDataset(Dataset):
    def __init__(self, items, root, transform):
        self.items, self.root, self.transform = items, root, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(os.path.join(self.root, "imgs", it["img_path"])).convert("RGB")
        return {"pixel_values": self.transform(img), "pid": it["pid"]}


class EvalTextDataset(Dataset):
    def __init__(self, items, tokenizer, text_len):
        self.rows = []
        for it in items:
            for c in it["captions"]:
                self.rows.append((c, it["pid"]))
        self.tokenizer, self.text_len = tokenizer, text_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cap, pid = self.rows[i]
        tok = self.tokenizer(
            cap,
            padding="max_length",
            truncation=True,
            max_length=self.text_len,
            return_tensors="pt",
        )
        return {
            "input_ids": tok["input_ids"][0],
            "attention_mask": tok["attention_mask"][0],
            "pid": pid,
        }
