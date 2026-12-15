#!/usr/bin/env python3
"""Package the FJCAI 2027 paper for Overleaf, as ONE flat folder (no subfolders).

    cd paper/fjcai2027
    python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   # build first
    python3 scripts/make_overleaf.py              # package + list what changed on Overleaf's copy
    python3 scripts/make_overleaf.py --uploaded   # after uploading: record what Overleaf now holds
    python3 scripts/make_overleaf.py --single     # one-file version (build/overleaf_single/) for a separate folder
    python3 scripts/make_overleaf.py --single --uploaded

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


SINGLE = os.path.join(PAPER, "build", "overleaf_single")
SINGLE_ZIP = os.path.join(PAPER, "build", "FJCAI2027_overleaf_single.zip")
SINGLE_MANIFEST = os.path.join(PAPER, "overleaf_single_manifest.json")
BEGIN, END = "% >>> BEGIN ", "% <<< END "
SINGLE_HEAD = (
    "% Single-file Overleaf version made by scripts/make_overleaf.py --single: compile with pdfLaTeX.\n"
    "% Each '% >>> BEGIN <file>' ... '% <<< END <file>' block is one file of the authors' repository:\n"
    "% edit the text freely, but keep the marker lines. The numbers (macro definitions and curve data\n"
    "% near the top, and the tables) come from the experiment logs: ask before changing them.\n")


def block(path, body):
    """Wrap the text of one repository file between marker lines."""
    assert body.endswith("\n") and f"{BEGIN}{path}\n" not in body and f"{END}{path}\n" not in body, path
    return f"{BEGIN}{path}\n{body}{END}{path}\n"


def build_single(files):
    r"""One main.tex with the sections, tables, macros and curve data inlined.

    The images, refs.bib and the IEEEtran class stay separate files. The inlined text keeps the
    exact tokens of the \input it replaces, so the PDF is unchanged, and split_single() recovers
    every repository file from the marker blocks (checked below on every build).
    """
    text = {n: d.decode("utf-8") for n, d in files.items() if n.endswith((".tex", ".csv"))}
    main = text["main.tex"]
    assert main.count(MAIN_EDITS[0][1]) == 1
    main = main.replace(MAIN_EDITS[0][1], SINGLE_HEAD)

    curves = "".join(block("generated/fjcai/" + n, "\\begin{filecontents*}[overwrite]{%s}\n%s\\end{filecontents*}\n" % (n, text[n]))
                     for n in sorted(text) if n.endswith(".csv"))  # written to files at compile time, read by pgfplots
    old = "\\input{macros.tex}\n"
    assert main.count(old) == 1
    main = main.replace(old, block("generated/fjcai/macros.tex", text["macros.tex"]) + curves)

    for name in sorted(n for n in text if re.fullmatch(r"\d\d_\w+\.tex", n)):
        body = text[name]
        for tab in re.findall(r"\\input\{\\gen\{(tab_\w+\.tex)\}\}", body):
            # "%" ends the line inside \resizebox{...}{!}{ without adding a space
            body = body.replace("\\input{\\gen{%s}}" % tab, "%\n" + block("generated/fjcai/" + tab, text[tab]))
        old = "\\input{%s}\n" % name[:-4]
        assert main.count(old) == 1, old
        main = main.replace(old, block("sections/" + name, body))
    assert "\\input{" not in "\n".join(l.split("%")[0] for l in main.splitlines()), "an \\input is left"

    single = {"main.tex": main.encode("utf-8")}
    for name in files:
        if name.endswith(".jpg") or name in ("refs.bib", "IEEEtran.cls", "IEEEtran.bst"):
            single[name] = files[name]
    assert split_single(main) == {k: text[k.split("/")[-1]] for k in split_single(main)}, "round trip failed"
    return single


def split_single(main):
    """Inverse of build_single for the text: {repository path: text} from the marker blocks."""
    out = {}
    pat = lambda p: re.compile(r"%s(%s)\n(.*?)%s\1\n" % (re.escape(BEGIN), p, re.escape(END)), re.S)
    for m in pat(r"generated/fjcai/tab_\w+\.tex").finditer(main):
        out[m.group(1)] = m.group(2)
    main = pat(r"generated/fjcai/tab_\w+\.tex").sub(lambda m: "\\input{\\gen{%s}}" % m.group(1)[len("generated/fjcai/"):],
                                                     main.replace("%\n" + BEGIN + "generated/fjcai/tab_", BEGIN + "generated/fjcai/tab_"))
    for m in pat(r"sections/\w+\.tex|generated/fjcai/macros\.tex").finditer(main):
        out[m.group(1)] = m.group(2)
    for m in pat(r"generated/fjcai/curve_\w+\.csv").finditer(main):
        body = m.group(2)
        first, rest = body.split("\n", 1)
        assert first.startswith("\\begin{filecontents*}") and rest.endswith("\\end{filecontents*}\n"), m.group(1)
        out[m.group(1)] = rest[:-len("\\end{filecontents*}\n")]
    return out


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
    if "--single" in sys.argv:
        single = build_single(files)
        if "--uploaded" in sys.argv:
            json.dump({n: sha(d) for n, d in sorted(single.items())}, open(SINGLE_MANIFEST, "w"), indent=1)
            print(f"recorded {len(single)} files as uploaded (single-file folder) -> {SINGLE_MANIFEST}")
            return
        write_dir(SINGLE, single)
        with zipfile.ZipFile(SINGLE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(single):
                z.write(os.path.join(SINGLE, name), name)
        print(f"single-file package: {SINGLE} ({len(single)} files: main.tex, refs.bib, IEEEtran.cls/.bst, "
              f"{sum(n.endswith('.jpg') for n in single)} images) and {SINGLE_ZIP}")
        return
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
