#!/usr/bin/env python3
"""Generate every number of the FJCAI 2027 paper from paper/results/ (stdlib only).

No experimental number is typed into the .tex sources: they all come from the macros and
tables written here. Rerun after anything in paper/results/ changes, then recompile:

    python3 paper/scripts/gen_tables.py
    cd paper/fjcai2027 && latexmk -pdf -outdir=build main.tex

Output: paper/generated/fjcai/{macros.tex, tab_partition.tex, tab_main.tex,
tab_ablation.tex, curve_*.csv}.

Conventions (see paper/results/README.md):
  * Headline numbers are taken at the LAST round of a run. best.pt is selected on the test
    set, so a peak value is test-set peeking and is only ever reported as a peak.
  * A run whose log is not in paper/results/ yet (B3 while it is running) is rendered as a
    visible \\todo{...}, never guessed.

The progress report (paper/main.tex) used an older version of this script that paired the
constant-LR run B5_v1 with the cosine centralized run; its files in paper/generated/ are
no longer regenerated.
"""
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
RES = os.path.join(PAPER, "results")
OUT = os.path.join(PAPER, "generated", "fjcai")
os.makedirs(OUT, exist_ok=True)

BATCH = 64  # drop_last=True, so a client of n samples performs floor(n/64) steps per epoch
METRICS = ("R@1", "R@5", "R@10", "mAP", "mINP")

# (macro prefix, file prefix, dataset, setting)
RUNS = [
    ("RstpCam", "B5c", "RSTPReid", "camera"),
    ("RstpIid", "B3", "RSTPReid", "iid"),
    ("RstpCen", "C1true", "RSTPReid", "centralized"),
    ("IcfgCam", "I5", "ICFG-PEDES", "camera"),
    ("IcfgIid", "I3", "ICFG-PEDES", "iid"),
    ("IcfgCen", "IC1true", "ICFG-PEDES", "centralized"),
]


# ---------------------------------------------------------------- helpers
def path(name):
    return os.path.join(RES, name)


def read_log(prefix):
    """Rows of <prefix>_log.csv, or None if the run is not in paper/results/ yet."""
    p = path(f"{prefix}_log.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return list(csv.DictReader(f))


def evals(rows):
    """{round: {metric: value}} for the evaluated rounds (others have empty cells)."""
    out = {}
    for r in rows:
        if r["R@1"] not in ("", None):
            out[int(r["round"])] = {m: float(r[m]) for m in METRICS}
    return out


def args_of(prefix):
    with open(path(f"{prefix}_args.json")) as f:
        return json.load(f)


macros = []


def macro(name, value):
    macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def todo(what):
    return f"\\todo{{{what}}}"


def f2(x):
    return f"{x:.2f}"


def thousands(n):
    return f"{n:,}"  # comma separator, as in the hand-typed numbers of the text


# ---------------------------------------------------------------- main runs
runs = {}
for key, prefix, dataset, setting in RUNS:
    rows = read_log(prefix)
    if rows is None:
        runs[key] = None
        for m in ("Ra", "Rb", "Rc", "Map", "Minp", "Loss", "Rounds", "Peak", "PeakRound"):
            macro(key + m, todo(prefix))
        continue
    a = args_of(prefix)
    ev = evals(rows)
    last = max(ev)
    peak_round = max(ev, key=lambda r: (ev[r]["R@1"], ev[r]["mAP"]))
    loss_last = float(rows[-1]["loss"])
    runs[key] = dict(prefix=prefix, args=a, ev=ev, last=last, rows=rows,
                     final=ev[last], loss=loss_last, peak_round=peak_round)
    assert last == a["rounds"] == int(rows[-1]["round"]), (prefix, last, a["rounds"])
    for m, tag in zip(METRICS, ("Ra", "Rb", "Rc", "Map", "Minp")):
        macro(key + tag, f2(ev[last][m]))
    macro(key + "Loss", f2(loss_last))
    macro(key + "Rounds", str(last))
    macro(key + "Peak", f2(ev[peak_round]["R@1"]))
    macro(key + "PeakRound", str(peak_round))


def gap(a, b, metric="R@1", name=None):
    """Last-round difference a - b, or a \\todo naming the missing run(s)."""
    if runs[a] is None or runs[b] is None:
        missing = ",".join(runs_prefix[k] for k in (a, b) if runs[k] is None)
        return todo(missing)
    return f2(runs[a]["final"][metric] - runs[b]["final"][metric])


runs_prefix = {k: p for k, p, _, _ in RUNS}
for ds in ("Rstp", "Icfg"):
    for a, b in (("Cen", "Cam"), ("Cen", "Iid"), ("Cam", "Iid")):
        macro(f"{ds}Gap{a}{b}", gap(ds + a, ds + b))
        macro(f"{ds}Gap{a}{b}Map", gap(ds + a, ds + b, "mAP"))

# ---------------------------------------------------------------- model / communication
a0 = runs["RstpCam"]["args"]
for k, _, _, _ in RUNS:  # every main run must share the adaptation and the schedule
    if runs[k] is None:
        continue
    a = runs[k]["args"]
    for f in ("trainable_params", "total_params", "lora_rank", "lora_alpha", "lora_targets",
              "loss", "lr", "lr_schedule", "warmup_rounds", "lr_min_ratio", "batch_size",
              "temperature", "weight_decay", "seed", "local_epochs"):
        if a.get(f) is not None and a0.get(f) is not None:
            assert a[f] == a0[f], (k, f, a[f], a0[f])

tr, tot = a0["trainable_params"], a0["total_params"]
up_mib = tr * 4 / 2**20
# Full-model exchange (federated full fine-tuning) sends CLIP itself, i.e. every
# parameter except the LoRA factors: total_params counts the injected LoRA too.
full = tot - tr
full_mib = full * 4 / 2**20
n_clients = 15
macro("nTrainable", thousands(tr))
macro("nTotalParams", thousands(tot))
macro("nTrainPct", f"{100 * tr / tot:.2f}")
macro("nLoraModules", str(a0["n_lora_modules"]))
macro("nUpMiB", f"{up_mib:.3f}")
macro("nFullMiB", f"{full_mib:.1f}")
macro("nFullParams", thousands(full))
macro("nUpRatio", f"{full / tr:.0f}")
macro("nRounds", str(a0["rounds"]))
macro("nWarmup", str(a0["warmup_rounds"]))
macro("nLrMinRatio", f"{a0['lr_min_ratio']:g}")
macro("nTemp", f"{a0['temperature']:g}")
macro("nWd", f"{a0['weight_decay']:g}")
macro("nBatch", str(a0["batch_size"]))
macro("nRank", str(a0["lora_rank"]))
macro("nAlpha", str(a0["lora_alpha"]))
macro("nSeed", str(a0["seed"]))
macro("nImgH", str(a0["img_h"]))
macro("nImgW", str(a0["img_w"]))
macro("nTextLen", str(a0["text_len"]))
macro("nPatches", str(a0["n_patches"]))
cum = float(runs["RstpCam"]["rows"][-1]["cum_uplink_MB"])
assert abs(cum - up_mib * n_clients * a0["rounds"]) < 0.1, cum
macro("nCumUpMiB", f"{cum:.1f}")
macro("nCumFullGiB", f"{full_mib * n_clients * a0['rounds'] / 1024:.1f}")

# ---------------------------------------------------------------- partitions
def load(name):
    with open(path(name)) as f:
        return json.load(f)


def sizes_rstp_camera():
    d = load("partition_stats.json")
    return ([c["num_images"] for c in d["per_client"]],
            [c["num_captions"] for c in d["per_client"]])


def sizes_rstp_iid():
    d = load("partition_stats_rstp_iid15.json")
    return [c["images"] for c in d["clients"]], [c["captions"] for c in d["clients"]]


def sizes_icfg(name):
    d = load(name)
    return [c["n_images"] for c in d["clients"]], [c["n_captions"] for c in d["clients"]]


def cv(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)) / m  # population std, as in the stats files


PARTS = {
    "RstpCam": sizes_rstp_camera(),
    "RstpIid": sizes_rstp_iid(),
    "IcfgCam": sizes_icfg("partition_stats_icfg_camera.json"),
    "IcfgIid": sizes_icfg("partition_stats_icfg_iid15.json"),
}
part = {}
for key, (imgs, caps) in PARTS.items():
    steps = sum(n // BATCH for n in caps)
    wsteps = sum(n * (n // BATCH) for n in caps) / sum(caps)
    # Table I counts image-text pairs (n_k, the FedAvg weight), not images
    part[key] = dict(k=len(imgs), lo=min(caps), hi=max(caps), cv=cv(caps), steps=steps,
                     wsteps=wsteps, n_img=sum(imgs), n_cap=sum(caps))
    macro(key + "Steps", str(steps))
    macro(key + "Wsteps", f"{wsteps:.0f}" if abs(wsteps - round(wsteps)) < 1e-9 else f"{wsteps:.1f}")
    macro(key + "ImgLo", thousands(min(imgs)))
    macro(key + "ImgHi", thousands(max(imgs)))
    macro(key + "Cv", f"{cv(imgs):.3f}")
    macro(key + "MaxSteps", str(max(caps) // BATCH))
for ds in ("Rstp", "Icfg"):
    cam, iid = part[ds + "Cam"], part[ds + "Iid"]
    assert cam["n_img"] == iid["n_img"] and cam["n_cap"] == iid["n_cap"], ds
    cen_steps = cam["n_cap"] // BATCH
    part[ds + "Cen"] = dict(k=1, lo=cam["n_cap"], hi=cam["n_cap"], cv=0.0, steps=cen_steps,
                            wsteps=float(cen_steps), n_img=cam["n_img"], n_cap=cam["n_cap"])
    macro(ds + "CenSteps", str(cen_steps))
    macro(ds + "TrainImg", thousands(cam["n_img"]))
    macro(ds + "TrainCap", thousands(cam["n_cap"]))
    macro(ds + "CamRatio", f"{cam['hi'] / cam['lo']:.0f}")  # same for images and pairs (2 or 1 per image)
macro("RstpIds", thousands(load("partition_stats.json")["total_train_identities"]))

# cross-check against the values the training session measured from client_loss.csv
for key, prefix in (("RstpCam", "B5c"), ("IcfgCam", "I5"), ("IcfgIid", "I3"), ("RstpIid", "B3")):
    p = path(f"{prefix}_client_loss.csv")
    if not os.path.exists(p):
        continue
    with open(p) as f:
        n = [int(r["n_samples"]) for r in csv.DictReader(f) if r["round"] == "1"]
    ws = sum(x * (x // BATCH) for x in n) / sum(n)
    assert abs(ws - part[key]["wsteps"]) < 0.05, (key, ws, part[key]["wsteps"])

# Fig. 2(b): image-text pairs of each camera client, both datasets, and the size of one IID client
rstp_clients = [c["client"] for c in load("partition_stats.json")["per_client"]]
icfg_clients = [c["client"] for c in load("partition_stats_icfg_camera.json")["clients"]]
assert rstp_clients == [f"cam_{i:02d}" for i in range(1, 16)], rstp_clients  # client k = camera k
assert icfg_clients == [str(i) for i in range(1, 16)], icfg_clients
with open(os.path.join(OUT, "camera_clients.csv"), "w") as f:
    f.write("cam,rstp,icfg\n")
    for i, (a, b) in enumerate(zip(PARTS["RstpCam"][1], PARTS["IcfgCam"][1]), 1):
        f.write(f"{i},{a},{b}\n")
for ds in ("Rstp", "Icfg"):
    iid = part[ds + "Iid"]
    macro(ds + "IidPairs", f"{iid['n_cap'] / iid['k']:.0f}")  # mean pairs per IID client (they differ by at most 1 image)
    macro(ds + "IidPairsLo", thousands(iid["lo"]))
    macro(ds + "IidPairsHi", thousands(iid["hi"]))

# Section IV-B / V: effective FedAvg weight of the three largest cameras. FedAvg weights client k by
# n_k, and with one local epoch it takes S_k = floor(n_k/b) steps, so its pull on the global model
# grows with n_k * S_k (FedNova's objective inconsistency).
for ds in ("Rstp", "Icfg"):
    caps = sorted(PARTS[ds + "Cam"][1], reverse=True)
    eff = [n * (n // BATCH) for n in caps]
    macro(ds + "TopThreePairsPct", f"{100 * sum(caps[:3]) / sum(caps):.0f}")
    macro(ds + "TopThreeEffPct", f"{100 * sum(eff[:3]) / sum(eff):.0f}")

# Dataset camera structure (paper/generated/fjcai/dataset_stats.json, written from the annotation
# files by paper/scripts/gen_dataset_stats.py; the analysis is in research/weekly-reports, weeks 11 and 15)
with open(os.path.join(OUT, "dataset_stats.json")) as f:
    dstats = json.load(f)
assert dstats["Rstp"]["small_cameras"] == dstats["Icfg"]["small_cameras"], "the seven smallest cameras differ"
small = dstats["Rstp"]["small_cameras"]
macro("SmallCams", ", ".join(str(c) for c in small[:-1]) + f" and {small[-1]}")
for ds in ("Rstp", "Icfg"):
    d = dstats[ds]
    assert d["n_cameras_train"] == d["n_cameras_test"] == 15, ds
    assert d["iid_clients"] == 15 and d["iid_cameras_per_client_min"] == 15, ds  # every IID client holds all cameras
    assert d["train_images"] == part[ds + "Cam"]["n_img"], ds
    macro(ds + "CamPerId", f"{d['mean_cameras_per_identity']:.1f}")
    macro(ds + "BothGroupsPct", f"{d['identities_in_both_groups_pct']:.0f}")
    macro(ds + "SmallTrainPct", f"{d['small_train_pct']:.1f}")
    macro(ds + "SmallTestPct", f"{d['small_test_pct']:.1f}")

with open(os.path.join(OUT, "tab_partition.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n"
            "Dataset & Setting & Clients & Pairs/client & CV & Steps & W.\\ steps\\\\\n\\midrule\n")
    for ds, name in (("Rstp", "RSTPReid"), ("Icfg", "ICFG-PEDES")):
        for s, label in (("Cam", "Non-IID (camera)"), ("Iid", "IID (random)"), ("Cen", "Centralized")):
            p = part[ds + s]
            rng = thousands(p["lo"]) if p["lo"] == p["hi"] else f"{thousands(p['lo'])}--{thousands(p['hi'])}"
            first = f"\\multirow{{3}}{{*}}{{{name}}}" if s == "Cam" else ""
            f.write(f"{first} & {label} & {p['k']} & {rng} & {p['cv']:.2f} & {p['steps']} & {p['wsteps']:.1f}\\\\\n")
        if ds == "Rstp":
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- main results table
with open(os.path.join(OUT, "tab_main.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
            "Dataset & Setting & R@1 & R@5 & R@10 & mAP & mINP & Loss\\\\\n\\midrule\n")
    for ds, name in (("Rstp", "RSTPReid"), ("Icfg", "ICFG-PEDES")):
        for s, label in (("Cen", "Centralized$^{\\ast}$" if ds == "Rstp" else "Centralized"),
                         ("Iid", "IID (random)"), ("Cam", "Non-IID (camera)")):
            first = f"\\multirow{{3}}{{*}}{{{name}}}" if s == "Cen" else ""
            r = runs[ds + s]
            if r is None:
                cells = [todo(runs_prefix[ds + s])] + [""] * 5
            else:
                cells = [f2(r["final"][m]) for m in METRICS] + [f2(r["loss"])]
                # no bold: the paper does not rank the two FL partitions (supervisor review, 14/12)
            f.write(f"{first} & {label} & " + " & ".join(cells) + "\\\\\n")
        if ds == "Rstp":
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- ablations (RSTPReid only)
# LR schedule: constant-LR federated run B5_v1 (code before the schedule existed) vs B5c.
v1 = evals(read_log("B5_v1"))
v2 = evals(read_log("B5_v2"))
R = a0["rounds"]
assert R in v1
macro("ConstRa", f2(v1[R]["R@1"]))
macro("ConstMap", f2(v1[R]["mAP"]))
lr_sum = sum(float(r["lr"]) for r in runs["RstpCam"]["rows"]) / a0["lr"]
macro("nLrBudgetCos", f"{lr_sum:.1f}")
macro("nLrBudgetConst", str(R))
common = sorted(set(v1) & set(v2))
noise = [abs(v1[r]["R@1"] - v2[r]["R@1"]) for r in common]
macro("nNoiseLo", f"{min(noise):.1f}")
macro("nNoiseHi", f"{max(noise):.1f}")
macro("nNoiseRoundLo", str(min(common)))
macro("nNoiseRoundHi", str(max(common)))

# Loss: centralized runs, same protocol except the loss (and the cosine horizon, 20 vs 30).
LOSS_RUNS = [("Sdm", "C1true", "SDM"), ("Infonce", "C1true_infonce", "InfoNCE"),
             ("Mpce", "C1true_mpce", "MPCE")]
loss_rows = []
for key, prefix, label in LOSS_RUNS:
    ev = evals(read_log(prefix))
    a = args_of(prefix)
    last = max(ev)
    pk = max(ev, key=lambda r: (ev[r]["R@1"], ev[r]["mAP"]))
    macro(f"Loss{key}Peak", f2(ev[pk]["R@1"]))
    macro(f"Loss{key}PeakEp", str(pk))
    macro(f"Loss{key}Final", f2(ev[last]["R@1"]))
    macro(f"Loss{key}FinalEp", str(last))
    macro(f"Loss{key}Drop", f2(ev[pk]["R@1"] - ev[last]["R@1"]))
    macro(f"Loss{key}Horizon", str(a["rounds"]))
    loss_rows.append((label, a["rounds"], last, ev[last], pk, ev[pk]))
    sdm_end = args_of("C1true")["rounds"]  # value of every loss run where the SDM run ends
    macro(f"Loss{key}AtSdmEnd", f2(ev[sdm_end]["R@1"]))
macro("LossSdmEnd", str(args_of("C1true")["rounds"]))

# Rank / budget: r=8 federated camera run with a 35-round cosine horizon.
r8 = read_log("B5c_r8")
r8a = args_of("B5c_r8")
r8e = evals(r8)
r8last = max(r8e)
macro("REightRa", f2(r8e[r8last]["R@1"]))
macro("REightMap", f2(r8e[r8last]["mAP"]))
macro("REightRounds", str(r8last))
macro("REightRank", str(r8a["lora_rank"]))
macro("REightParams", thousands(r8a["trainable_params"]))
macro("REightUpMiB", f"{r8a['uplink_mb_fp32']:.2f}")

with open(os.path.join(OUT, "tab_ablation.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}lllccc@{}}\n\\toprule\n"
            "Factor & Variant & Rnd. & R@1 & mAP & Peak R@1\\\\\n\\midrule\n")
    cam = runs["RstpCam"]
    f.write(f"\\multirow{{2}}{{*}}{{\\shortstack[l]{{LR schedule\\\\(FL, camera)}}}} & Cosine$^{{\\dagger}}$ & "
            f"{cam['last']} & {f2(cam['final']['R@1'])} & {f2(cam['final']['mAP'])} & --\\\\\n")
    f.write(f" & Constant & {R} & {f2(v1[R]['R@1'])} & {f2(v1[R]['mAP'])} & --\\\\\n\\midrule\n")
    for i, (label, horizon, last, fin, pk, pkv) in enumerate(loss_rows):
        first = "\\multirow{3}{*}{\\shortstack[l]{Loss\\\\(centralized)}}" if i == 0 else ""
        dag = "$^{\\dagger}$" if label == "SDM" else ""
        f.write(f"{first} & {label}{dag} & {last}/{horizon} & {f2(fin['R@1'])} & {f2(fin['mAP'])} & "
                f"{pkv['R@1']:.2f} ({pk})\\\\\n")
    f.write("\\midrule\n")
    f.write(f"\\shortstack[l]{{Rank and budget\\\\(FL, camera)}} & $r{{=}}{r8a['lora_rank']}$ & "
            f"{r8last} & {f2(r8e[r8last]['R@1'])} & {f2(r8e[r8last]['mAP'])} & --\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- gap over rounds (FL camera vs centralized)
# Rounds evaluated in both runs; the RSTPReid centralized run stops at 20.
for ds in ("Rstp", "Icfg"):
    cam, cen = runs[ds + "Cam"], runs[ds + "Cen"]
    common = sorted(set(cam["ev"]) & set(cen["ev"]))
    gaps = {r: cen["ev"][r]["R@1"] - cam["ev"][r]["R@1"] for r in common}
    first = 5 if 5 in gaps else common[0]
    macro(ds + "GapRoundFirst", str(first))
    macro(ds + "GapAtFirst", f2(gaps[first]))
    macro(ds + "GapRoundLastCommon", str(common[-1]))
    macro(ds + "GapAtLastCommon", f2(gaps[common[-1]]))
    later = [gaps[r] for r in common if r >= first]
    macro(ds + "GapMin", f2(min(later)))
    macro(ds + "GapMax", f2(max(later)))

# ---------------------------------------------------------------- per-client final training loss
# Mean local training loss of each client in the last round (client_loss.csv), against size.
TOPK = 4
for key, prefix in (("RstpCam", "B5c"), ("IcfgCam", "I5"), ("IcfgIid", "I3"), ("RstpIid", "B3")):
    p = path(f"{prefix}_client_loss.csv")
    out = os.path.join(OUT, f"clients_{key}.csv")
    if not os.path.exists(p):
        if os.path.exists(out):
            os.remove(out)
        for m in ("LossLo", "LossHi", "TopLoss", "RestLoss", "TopShare"):
            macro(key + m, todo(prefix))
        continue
    with open(p) as f:
        rows = list(csv.DictReader(f))
    last = max(int(r["round"]) for r in rows)
    fin = sorted(((int(r["n_samples"]), float(r["loss"]), r["client_id"]) for r in rows
                  if int(r["round"]) == last), reverse=True)
    assert len(fin) == 15, (prefix, len(fin))
    with open(out, "w") as f:
        f.write("n,loss,client\n")
        for n, l, c in fin:
            f.write(f"{n},{l:.4f},{c}\n")
    losses = [l for _, l, _ in fin]
    top, rest = fin[:TOPK], fin[TOPK:]
    macro(key + "LossLo", f2(min(losses)))
    macro(key + "LossHi", f2(max(losses)))
    macro(key + "TopLoss", f2(sum(l for _, l, _ in top) / len(top)))
    macro(key + "RestLoss", f2(sum(l for _, l, _ in rest) / len(rest)))
    macro(key + "TopShare", f"{100 * sum(n for n, _, _ in top) / sum(n for n, _, _ in fin):.1f}")
macro("nTopK", "four")

# ---------------------------------------------------------------- published centralized results
# Numbers reported by other papers. Each row of the CSV names its source (paper version and
# table); they are not our measurements and never feed the macros of our own results.
PUB_CSV = os.path.join(PAPER, "fjcai2027", "data", "published_results.csv")
with open(PUB_CSV) as f:
    pub_rows = list(csv.DictReader(f))
pub = {}
for row in pub_rows:
    pub.setdefault((row["method"], row["cite_key"], row["trainable_M"]), {})[row["dataset"]] = row
DS_NAMES = (("Rstp", "RSTPReid"), ("Icfg", "ICFG-PEDES"))
for k, by_ds in pub.items():
    assert set(by_ds) == {"RSTPReid", "ICFG-PEDES"}, k
macro("nTrainableM", f"{tr / 1e6:.2f}")


def mparams(m):
    return f"{float(m):g}M"


with open(os.path.join(OUT, "tab_published.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}lrcccc@{}}\n\\toprule\n"
            " & & \\multicolumn{2}{c}{RSTPReid} & \\multicolumn{2}{c}{ICFG-PEDES}\\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\n"
            "Method & Trainable & R@1 & mAP & R@1 & mAP\\\\\n\\midrule\n")
    for (name, key, m), by_ds in pub.items():
        cells = [f"{float(by_ds[d][c]):.2f}" for _, d in DS_NAMES for c in ("R1", "mAP")]
        f.write(f"{name}~\\cite{{{key}}} & {mparams(m)} & " + " & ".join(cells) + "\\\\\n")
    f.write("\\midrule\n")
    for s_key, label in (("Cen", "Ours, centralized"), ("Cam", "Ours, FL non-IID (camera)")):
        cells = []
        for ds, _ in DS_NAMES:
            r = runs[ds + s_key]
            star = "$^{\\ast}$" if ds + s_key == "RstpCen" else ""
            cells += [f2(r["final"]["R@1"]) + star, f2(r["final"]["mAP"])]
        f.write(f"{label} & {tr / 1e6:.2f}M & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# text macros, with the claims they support checked here
clip = pub[("CLIP fine-tuning (InfoNCE)", "jiang2023crossmodalimplicitrelationreasoning", "150")]
clip_rstp = float(clip["RSTPReid"]["R1"])
cen_rstp, cam_rstp = runs["RstpCen"]["final"]["R@1"], runs["RstpCam"]["final"]["R@1"]
assert cen_rstp > clip_rstp > cam_rstp
macro("PubRstpCenOverClip", f2(cen_rstp - clip_rstp))
macro("PubRstpCamBelowClip", f2(clip_rstp - cam_rstp))
icfg_min = min(float(v["ICFG-PEDES"]["R1"]) for v in pub.values())
assert runs["IcfgCen"]["final"]["R@1"] < icfg_min and runs["IcfgCam"]["final"]["R@1"] < icfg_min
clip_icfg = float(clip["ICFG-PEDES"]["R1"])
cen_icfg = runs["IcfgCen"]["final"]["R@1"]
assert cen_icfg < clip_icfg
macro("PubIcfgCenBelowClip", f2(clip_icfg - cen_icfg))

# ---------------------------------------------------------------- optimizer-state memory (Section V-D)
# Per-client memory for weight gradients and AdamW moments: one fp32 gradient and two fp32
# moments per trainable parameter. Mixed precision keeps the parameters in fp32, and
# experiments/clip_lora_fedavg/federated.py builds AdamW over the trainable parameters only.
STATE_BYTES = 3 * 4
macro("nStateMiB", f"{tr * STATE_BYTES / 2**20:.1f}")
macro("nFullStateGiB", f"{full * STATE_BYTES / 2**30:.2f}")

# ---------------------------------------------------------------- curves for the figure
# ICFG-PEDES is evaluated every 5 rounds; RSTPReid is plotted on the same grid so the two
# panels match (its every-round values still feed the gap macros above). The last
# evaluated round is always kept.
CURVE_STEP = 5
for key, prefix, _, _ in RUNS:
    r = runs[key]
    p = os.path.join(OUT, f"curve_{key}.csv")
    if r is None:
        if os.path.exists(p):
            os.remove(p)
        continue
    with open(p, "w") as f:
        f.write("round,r1,map\n")
        last = max(r["ev"])
        for rnd in sorted(r["ev"]):
            if rnd % CURVE_STEP and rnd != last:
                continue
            f.write(f"{rnd},{r['ev'][rnd]['R@1']:.4f},{r['ev'][rnd]['mAP']:.4f}\n")

# ---------------------------------------------------------------- write macros
with open(os.path.join(OUT, "macros.tex"), "w") as f:
    f.write("% generated by paper/scripts/gen_tables.py -- do not edit by hand\n")
    f.write("\n".join(macros) + "\n")

missing = [runs_prefix[k] for k in runs_prefix if runs[k] is None]
print("generated ->", OUT, sorted(os.listdir(OUT)))
print("missing runs (rendered as \\todo):", missing or "none")
