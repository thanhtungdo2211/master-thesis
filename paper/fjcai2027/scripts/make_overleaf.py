#!/usr/bin/env python3
"""Package the FJCAI 2027 paper as a self-contained Overleaf project.

    cd paper/fjcai2027
    python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   # build first
    python3 scripts/make_overleaf.py

Writes build/overleaf/ (the project tree) and FJCAI2027_overleaf.zip (the same tree, zipped).
The repository keeps the generated tables in ../generated/fjcai/ and the bibliography in
../refs.bib. The package moves them inside the project and rewrites the two paths in main.tex:
  generated/   macros.tex, tab_*.tex and curve_*.csv that the sections use
  refs.bib     only the entries the paper cites (from build/main.aux)
Everything else (sections/*.tex, IEEEtran.cls, IEEEtran.bst) is copied unchanged.
Compile on Overleaf with pdfLaTeX; main document main.tex.
"""
import os
import re
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)                       # paper/fjcai2027
GEN = os.path.join(PAPER, "..", "generated", "fjcai")
BIB = os.path.join(PAPER, "..", "refs.bib")
AUX = os.path.join(PAPER, "build", "main.aux")
OUT = os.path.join(PAPER, "build", "overleaf")
ZIP = os.path.join(PAPER, "FJCAI2027_overleaf.zip")

MAIN_EDITS = [
    ("% Build: python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   (needs vntex: package 'vietnam')\n"
     "% Markdown review copy (FJCAI2027_draft.md + md/*.png): after building, run  python3 scripts/to_markdown.py\n",
     "% Overleaf package made by scripts/make_overleaf.py: compile with pdfLaTeX, main document main.tex.\n"
     "% The numbers in generated/ are produced from the experiment logs in the authors' repository.\n"),
    ("\\input{../generated/fjcai/macros.tex}", "\\input{generated/macros.tex}"),
    ("\\newcommand{\\gen}[1]{../generated/fjcai/#1}", "\\newcommand{\\gen}[1]{generated/#1}"),
]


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


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "sections"))
    os.makedirs(os.path.join(OUT, "generated"))

    main_tex = open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
    for old, new in MAIN_EDITS:
        assert main_tex.count(old) == 1, old
        main_tex = main_tex.replace(old, new)
    code = [l.split("%")[0] for l in main_tex.splitlines()]  # ignore comments
    assert not any("../" in l for l in code), "main.tex still points outside the project"
    open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8").write(main_tex)

    used = {"macros.tex"}
    for name in sorted(os.listdir(os.path.join(PAPER, "sections"))):
        src = open(os.path.join(PAPER, "sections", name), encoding="utf-8").read()
        assert "../" not in src, name
        used |= set(re.findall(r"\\gen\{([^}]+)\}", src))
        shutil.copy(os.path.join(PAPER, "sections", name), os.path.join(OUT, "sections", name))
    for name in sorted(used):
        shutil.copy(os.path.join(GEN, name), os.path.join(OUT, "generated", name))

    cited = [l.split("{")[1].split("}")[0] for l in open(AUX) if l.startswith("\\bibcite")]
    bib = dict(entries(open(BIB, encoding="utf-8").read()))
    missing = [k for k in cited if k not in bib]
    assert not missing, missing
    with open(os.path.join(OUT, "refs.bib"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(bib[k] for k in cited) + "\n")

    for name in ("IEEEtran.cls", "IEEEtran.bst"):
        shutil.copy(os.path.join(PAPER, name), os.path.join(OUT, name))

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for name in sorted(files):
                p = os.path.join(root, name)
                z.write(p, os.path.relpath(p, OUT))
    n = sum(len(fs) for _, _, fs in os.walk(OUT))
    print(f"wrote {OUT} ({n} files, {len(cited)} references) and {ZIP}")


if __name__ == "__main__":
    main()
