#!/usr/bin/env python3
"""Compare the Overleaf copy of the paper with the repository, and pull edits made on Overleaf.

    cd paper/fjcai2027
    python3 scripts/pull_overleaf.py /mnt/c/Users/admin/Downloads/<project>.zip          # report
    python3 scripts/pull_overleaf.py /mnt/c/Users/admin/Downloads/<project>.zip --apply  # pull

The zip is Overleaf's "Menu > Download > Source" of the whole project; only the paper folder
(--folder, default FJCAI2027-fl-lora-tbps) is read. Each file of that folder is compared three
ways: Overleaf now, what we last uploaded (overleaf_manifest.json), and the package the
repository builds now (scripts/make_overleaf.py):
  unchanged        Overleaf still holds what we uploaded
  edited on Overleaf  someone changed it there; the repository has not changed it since
  CONFLICT         changed on both sides: merge by hand
With --apply, section files edited only on Overleaf (NN_*.tex) are copied into sections/.
Every file that differs is also saved to build/overleaf_pulled/ for review. Edits to main.tex,
refs.bib or the generated numbers are reported, never applied: main.tex has rewritten paths,
and the numbers must come from paper/scripts/gen_tables.py.
"""
import os
import re
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_overleaf import PAPER, build_package, load_manifest, sha  # noqa: E402

PULLED = os.path.join(PAPER, "build", "overleaf_pulled")
SECTION = re.compile(r"^\d\d_\w+\.tex$")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit(__doc__)
    folder = "FJCAI2027-fl-lora-tbps"
    for a in sys.argv[1:]:
        if a.startswith("--folder="):
            folder = a.split("=", 1)[1]
    apply = "--apply" in sys.argv

    with zipfile.ZipFile(args[0]) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        prefix = next((n[:n.index(folder) + len(folder) + 1] for n in names if f"{folder}/" in n), None)
        if prefix is None:
            raise SystemExit(f"no folder {folder}/ in {args[0]}")
        ov = {n[len(prefix):]: z.read(n) for n in names
              if n.startswith(prefix) and "/" not in n[len(prefix):]}

    manifest = load_manifest()
    repo = build_package()
    if os.path.isdir(PULLED):
        shutil.rmtree(PULLED)
    os.makedirs(PULLED)

    pulled, report = [], []
    for name in sorted(set(ov) | set(repo)):
        o, r, m = ov.get(name), repo.get(name), manifest.get(name)
        if o is None:
            report.append((name, "missing on Overleaf"))
            continue
        if r is None:
            report.append((name, "only on Overleaf (new file there)"))
        elif sha(o) == sha(r):
            continue  # identical on both sides
        elif m is not None and sha(o) == m:
            report.append((name, "unchanged on Overleaf (repo is newer: upload it)"))
            continue
        elif m is not None and sha(r) == m:
            report.append((name, "edited on Overleaf" + ("" if SECTION.match(name) else
                           " (not pulled: merge main.tex/refs.bib by hand; numbers come from gen_tables.py)")))
            if apply and SECTION.match(name):
                with open(os.path.join(PAPER, "sections", name), "wb") as f:
                    f.write(o)
                pulled.append(name)
        else:
            report.append((name, "CONFLICT: changed on Overleaf and in the repo" if m else
                           "differs (no manifest to tell which side changed)"))
        with open(os.path.join(PULLED, name), "wb") as f:
            f.write(o)

    for name, what in report:
        print(f"  {name:28s} {what}")
    if not report:
        print("Overleaf and the repository hold the same paper.")
    print(f"Overleaf versions of the differing files: {PULLED}")
    if pulled:
        print("pulled into sections/:", ", ".join(pulled))
        print("next: rebuild, then python3 scripts/make_overleaf.py --uploaded")


if __name__ == "__main__":
    main()
