#!/usr/bin/env python3
"""Top-k retrieval example for the paper's qualitative figure (Fig. 4).

    cd /home/tung/code/master-thesis
    .venv/bin/python paper/fjcai2027/scripts/qualitative_topk.py \
        --run_dir data/runs/B5_camera_lora4-20260712 --root data/RSTPReid

Loads the LAST-round checkpoint of a run (checkpoint.pt, round 25; never best.pt, which is chosen
on the test set), evaluates it on the RSTPReid test split with the training code's own evaluation,
and checks that R@1/R@5/R@10/mAP match the run's log at that round (so the figure shows the model
whose numbers the paper reports). It then draws ONE textual query at random with a fixed seed
(no hand picking) and writes its top-k gallery images to paper/generated/fjcai/qualitative_<tag>.json.
The images are copied to paper/fjcai2027/figures/persons/rstp_<file>.jpg (git-ignored dataset images).
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments"))

import torch  # noqa: E402

from clip_lora_fedavg.clip_model import build_model  # noqa: E402
from clip_lora_fedavg.data import build_transforms, load_annotations  # noqa: E402
from clip_lora_fedavg.evaluate import compute_metrics, extract_features  # noqa: E402
from clip_lora_fedavg.infer import load_checkpoint_state, load_model_args  # noqa: E402
from clip_lora_fedavg.lora import load_trainable_state_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", default="B5c")
    ap.add_argument("--log", default=None, help="log.csv to check against (default: paper/results/<tag>_log.csv)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clip_dir", default=None,
                    help="local folder with the same CLIP weights as the run (e.g. a safetensors copy, needed when\n                         transformers refuses the cached pytorch_model.bin with torch < 2.6)")
    args = ap.parse_args()

    ckpt = torch.load(os.path.join(args.run_dir, "checkpoint.pt"), map_location="cpu", weights_only=False)
    rnd = ckpt["round"]
    model_args = load_model_args(args.run_dir)
    if args.clip_dir:
        model_args.clip_name = args.clip_dir  # the metric check below confirms the weights are the same
    model, tokenizer, _ = build_model(model_args)
    load_trainable_state_dict(model, load_checkpoint_state(args.run_dir, "checkpoint.pt"))
    model.eval()

    test = load_annotations(args.root)["test"]
    tf = build_transforms(model_args.img_h, model_args.img_w, is_train=False)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    i_f, i_p, t_f, t_p = extract_features(model, test, args.root, tf, tokenizer, model_args.text_len, "cpu")
    metrics = compute_metrics(t_f, t_p, i_f, i_p)

    # the figure must show the model whose numbers the paper reports
    log = args.log or os.path.join(REPO, "paper", "results", f"{args.tag}_log.csv")
    with open(log) as f:
        row = next(r for r in csv.DictReader(f) if int(r["round"]) == rnd)
    for m, col in (("R@1", "R@1"), ("R@5", "R@5"), ("R@10", "R@10"), ("mAP", "mAP")):
        logged = float(row[col])
        got = float(metrics[m])
        print(f"{m}: re-evaluated {got:.2f}, logged at round {rnd} {logged:.2f}")
        assert abs(got - logged) < 0.3, (m, got, logged)

    # gallery order = test items; query order = captions of the test items, as in EvalTextDataset
    gallery = [it["img_path"] for it in test]
    queries = [(c, it["pid"]) for it in test for c in it["captions"]]
    q = random.Random(args.seed).randrange(len(queries))
    text, pid = queries[q]
    sims = t_f[q] @ i_f.T
    order = torch.argsort(sims, descending=True).tolist()
    top = order[: args.k]
    n_pos = int((i_p == pid).sum())
    first_hit = next(r for r, j in enumerate(order, 1) if int(i_p[j]) == pid)
    out = {
        "run_dir": os.path.relpath(args.run_dir, REPO), "round": rnd, "seed": args.seed,
        "metrics": {m: round(float(metrics[m]), 2) for m in ("R@1", "R@5", "R@10", "mAP")},
        "query_index": q, "query": text, "query_pid": pid, "n_gallery_images_of_pid": n_pos,
        "rank_of_first_match": first_hit,
        "topk": [{"rank": r, "img": gallery[j], "pid": int(i_p[j]), "match": int(i_p[j]) == pid,
                  "cos": round(float(sims[j]), 4)} for r, j in enumerate(top, 1)],
    }
    gen = os.path.join(REPO, "paper", "generated", "fjcai", f"qualitative_{args.tag}.json")
    with open(gen, "w") as f:
        json.dump(out, f, indent=1)
    persons = os.path.join(REPO, "paper", "fjcai2027", "figures", "persons")
    for t in out["topk"]:
        shutil.copy(os.path.join(args.root, "imgs", t["img"]), os.path.join(persons, "rstp_" + t["img"]))
    print(json.dumps({k: out[k] for k in ("query_index", "query", "query_pid", "n_gallery_images_of_pid",
                                          "rank_of_first_match")}, indent=1))
    print([(t["rank"], t["img"], t["match"]) for t in out["topk"]])


if __name__ == "__main__":
    main()
