#!/usr/bin/env python3
"""Package the FJCAI 2027 paper for Overleaf, as ONE flat folder (no subfolders).

    cd paper/fjcai2027
    python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   # build first
    python3 scripts/make_overleaf.py              # package + list what changed on Overleaf's copy
    python3 scripts/make_overleaf.py --uploaded   # after uploading: record what Overleaf now holds

Outputs (all in the git-ignored build/, except the manifest):
  build/overleaf/          all files (sections, tables, images), flat: select all and upload into the Overleaf folder
  build/overleaf_update/   only the files that differ from overleaf_manifest.json
  build/FJCAI2027_overleaf.zip  the full package (for "New Project > Upload Project")
  overleaf_manifest.json   hashes of the package last uploaded (written by --uploaded)

Overleaf extracts a zip only when it creates a new project; inside an existing project it
uploads files one by one. Hence the flat folder: one upload, no folders to create.
The repository keeps the sections in sections/, the generated tables in ../generated/fjcai/
and the bibliography in ../refs.bib. The package puts them next to main.tex and rewrites the
paths in main.tex; refs.bib keeps only the entries the paper cites (from build/main.aux).
Compile on Overleaf with pdfLaTeX, main document <folder>/main.tex.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)                       # paper/fjcai2027
GEN = os.path.join(PAPER, "..", "generated", "fjcai")
BIB = os.path.join(PAPER, "..", "refs.bib")
AUX = os.path.join(PAPER, "build", "main.aux")
OUT = os.path.join(PAPER, "build", "overleaf")
UPDATE = os.path.join(PAPER, "build", "overleaf_update")
ZIP = os.path.join(PAPER, "build", "FJCAI2027_overleaf.zip")
MANIFEST = os.path.join(PAPER, "overleaf_manifest.json")

MAIN_EDITS = [
    ("% Build: python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   (needs vntex: package 'vietnam')\n"
     "% Markdown review copy (build/review/FJCAI2027_draft.md): after building, run  python3 scripts/to_markdown.py\n",
     "% Overleaf package made by scripts/make_overleaf.py: compile with pdfLaTeX, main document main.tex.\n"
     "% The numbers in macros.tex, tab_*.tex and curve_*.csv come from the experiment logs in the\n"
     "% authors' repository: edit the text files (NN_*.tex), not those.\n"),
    ("\\input{../generated/fjcai/macros.tex}", "\\input{macros.tex}"),
    ("\\newcommand{\\gen}[1]{../generated/fjcai/#1}", "\\newcommand{\\gen}[1]{#1}"),
    ("\\newcommand{\\figdir}{figures/persons/}", "\\newcommand{\\figdir}{}"),
]
PERSONS = os.path.join(PAPER, "figures", "persons")   # RSTPReid images of Fig. 1, rstp_<file>.jpg


def entries(bib):
    """Yield (key, text) for each @type{key, ...} entry, matching braces."""
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib):
        depth, k = 0, bib.index("{", m.start())
        while True:
            depth += {"{": 1, "}": -1}.get(bib[k], 0)
            if depth == 0:
                break
            k += 1
        yield m.group(1), bib[m.start():k + 1]


def build_package():
    """Return {file name: bytes} of the flat Overleaf package."""
    files = {}
    main_tex = open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
    for old, new in MAIN_EDITS:
        assert main_tex.count(old) == 1, old
        main_tex = main_tex.replace(old, new)
    main_tex = main_tex.replace("\\input{sections/", "\\input{")
    code = [l.split("%")[0] for l in main_tex.splitlines()]  # ignore comments
    assert not any("../" in l or "sections/" in l for l in code), "main.tex still points into a folder"
    files["main.tex"] = main_tex.encode("utf-8")

    used = {"macros.tex"}
    for name in sorted(os.listdir(os.path.join(PAPER, "sections"))):
        data = open(os.path.join(PAPER, "sections", name), "rb").read()
        assert b"../" not in data, name
        used |= set(re.findall(r"\\gen\{([^}]+)\}", data.decode("utf-8")))
        files[name] = data
    for name in sorted(used):
        assert name not in files, f"name clash: {name}"
        files[name] = open(os.path.join(GEN, name), "rb").read()

    # images of Fig. 1: every rstp_<stem>.jpg whose stem the sections mention
    text = b"".join(files[n] for n in files if n.endswith(".tex")).decode("utf-8")
    for name in sorted(os.listdir(PERSONS)):
        stem = name[len("rstp_"):-len(".jpg")]
        if stem in text:
            assert name not in files, f"name clash: {name}"
            files[name] = open(os.path.join(PERSONS, name), "rb").read()

    cited = [l.split("{")[1].split("}")[0] for l in open(AUX) if l.startswith("\\bibcite")]
    bib = dict(entries(open(BIB, encoding="utf-8").read()))
    missing = [k for k in cited if k not in bib]
    assert not missing, missing
    files["refs.bib"] = ("\n\n".join(bib[k] for k in cited) + "\n").encode("utf-8")

    for name in ("IEEEtran.cls", "IEEEtran.bst"):
        files[name] = open(os.path.join(PAPER, name), "rb").read()
    return files


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_manifest():
    if not os.path.exists(MANIFEST):
        return {}
    return json.load(open(MANIFEST))


def write_dir(path, files):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)
    for name, data in files.items():
        with open(os.path.join(path, name), "wb") as f:
            f.write(data)


def main():
    files = build_package()
    if "--uploaded" in sys.argv:
        json.dump({n: sha(d) for n, d in sorted(files.items())}, open(MANIFEST, "w"), indent=1)
        print(f"recorded {len(files)} files as uploaded to Overleaf -> {MANIFEST}")
        return

    write_dir(OUT, files)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.write(os.path.join(OUT, name), name)

    manifest = load_manifest()
    changed = sorted(n for n, d in files.items() if manifest.get(n) != sha(d))
    removed = sorted(n for n in manifest if n not in files)
    write_dir(UPDATE, {n: files[n] for n in changed})
    print(f"package: {OUT} ({len(files)} files) and {ZIP}")
    if not manifest:
        print("no overleaf_manifest.json yet: first upload, take every file in build/overleaf/")
    print(f"to upload ({len(changed)}), also copied to {UPDATE}:")
    for n in changed:
        print("   ", n)
    if removed:
        print("delete on Overleaf (no longer in the package):", ", ".join(removed))
    print("after uploading, run: python3 scripts/make_overleaf.py --uploaded")


if __name__ == "__main__":
    main()
