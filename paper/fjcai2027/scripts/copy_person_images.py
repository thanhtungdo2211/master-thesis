#!/usr/bin/env python3
"""Recreate figures/persons/ (git-ignored RSTPReid images of Figs. 1, 2 and 4) from the dataset.

    cd paper/fjcai2027 && python3 scripts/copy_person_images.py [--root ../../data/RSTPReid]

Every RSTPReid file stem (pid_c<cam>_<seq>) that the section files or figures/src/*.tex mention is copied from
<root>/imgs/<stem>.jpg to figures/persons/rstp_<stem>.jpg. Fig. 4's stems are written into
sections/05_results.tex from paper/generated/fjcai/qualitative_B5c.json, so they are found too.
"""
import glob
import os
import re
import shutil
import sys

PAPER = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
root = os.path.join(PAPER, "..", "..", "data", "RSTPReid")
if "--root" in sys.argv:
    root = sys.argv[sys.argv.index("--root") + 1]
out = os.path.join(PAPER, "figures", "persons")
os.makedirs(out, exist_ok=True)

stems = set()
for p in glob.glob(os.path.join(PAPER, "sections", "*.tex")) + glob.glob(os.path.join(PAPER, "figures", "src", "*.tex")):
    stems |= set(re.findall(r"\b(\d{4}_c\d{1,2}_\d{4})\b", open(p, encoding="utf-8").read()))
missing = []
for s in sorted(stems):
    src = os.path.join(root, "imgs", s + ".jpg")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(out, f"rstp_{s}.jpg"))
    else:
        missing.append(s)
print(f"copied {len(stems) - len(missing)} images to {out}")
if missing:
    raise SystemExit(f"not found in {root}/imgs: {missing}")
