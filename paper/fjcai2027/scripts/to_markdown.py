#!/usr/bin/env python3
"""Render the FJCAI 2027 paper as Markdown for review (build/review/FJCAI2027_draft.md).

The Markdown is a read-only VIEW of the LaTeX sources: edit sections/*.tex, never the .md.
It expands the number macros of ../generated/fjcai/macros.tex, numbers citations, sections,
tables, figures and equations exactly as in the PDF (read from build/main.aux and
build/main.bbl), converts the generated tables to Markdown tables, and renders the two TikZ
figures to PNG (md/fig*.png) with the same widths as in the paper.

    cd paper/fjcai2027
    python3 ../scripts/gen_tables.py && latexmk -pdf -outdir=build main.tex   # build first
    python3 scripts/to_markdown.py

Handles only the LaTeX subset used by this paper.
"""
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)  # paper/fjcai2027
GEN = os.path.normpath(os.path.join(PAPER, "..", "generated", "fjcai"))
PERSONS = os.path.join(PAPER, "figures", "persons")  # RSTPReid images of Fig. 1
BUILD = os.path.join(PAPER, "build")
OUT_MD = os.path.join(PAPER, "build", "review", "FJCAI2027_draft.md")
FIG_DIR = os.path.join(PAPER, "build", "review", "md")
# Measured from the paper layout (\the\columnwidth, \the\textwidth).
COLUMNWIDTH, TEXTWIDTH = "210.47917pt", "439.02583pt"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------- brace helpers
def group(s, i):
    """s[i] == '{': return (content, index after the matching '}')."""
    assert s[i] == "{", s[i:i + 30]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces: " + s[i:i + 60])


def replace_cmd(s, name, fn, nargs=1, opt=False):
    """Replace \\name[opt]{a1}...{an} by fn(*args)."""
    out, i, pat = [], 0, "\\" + name
    while True:
        k = s.find(pat, i)
        if k < 0:
            out.append(s[i:])
            return "".join(out)
        end = k + len(pat)
        if end < len(s) and (s[end].isalpha()):  # a longer command name
            out.append(s[i:end])
            i = end
            continue
        out.append(s[i:k])
        j = end
        if opt and j < len(s) and s[j] == "[":
            j = s.index("]", j) + 1
        args = []
        for _ in range(nargs):
            while s[j] in " \n":
                j += 1
            a, j = group(s, j)
            args.append(a)
        out.append(fn(*args))
        i = j


def env_blocks(s, env):
    """Yield (start, end, body) of every \\begin{env}...\\end{env}."""
    b, e = "\\begin{%s}" % env, "\\end{%s}" % env
    i = 0
    while True:
        k = s.find(b, i)
        if k < 0:
            return
        m = s.index(e, k)
        yield k, m + len(e), s[k + len(b):m]
        i = m + len(e)


# ---------------------------------------------------------------- data from the build
macros = {}
for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", read(os.path.join(GEN, "macros.tex")), re.M):
    macros[m.group(1)] = m.group(2)
aux = read(os.path.join(BUILD, "main.aux"))
cites = {k: n for k, n in re.findall(r"\\bibcite\{([^}]*)\}\{(\d+)\}", aux)}
# subsection labels are written as {\mbox {III-D}}: keep the inner text
labels = {k: v for k, v in re.findall(r"\\newlabel\{([^}]*)\}\{\{(?:\\mbox\s*\{)?([^{}]*)\}", aux)}


def expand_macros(s):
    for name in sorted(macros, key=len, reverse=True):
        s = re.sub(r"\\" + name + r"(\{\}|(?![A-Za-z]))", lambda _m, v=macros[name]: v, s)
    return s


def strip_comments(s):
    # a line that holds only a comment is dropped: left empty it would end a paragraph,
    # which breaks a \tikzset that has comment lines inside it
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in s.split("\n")
                     if not re.match(r"\s*%", line))


# ---------------------------------------------------------------- inline conversion
def if_file_exists(path, then, other):
    path = re.sub(r"\\gen\{([^}]*)\}", lambda m: os.path.join(GEN, m.group(1)), path)
    return then if os.path.exists(path) else other


def inline(s):
    s = expand_macros(s)
    s = replace_cmd(s, "IfFileExists", if_file_exists, nargs=3)
    s = replace_cmd(s, "todo", lambda a: f"**[TODO: {a}]**")
    # cite.sty sorts the numbers of a multi-key \cite and compresses runs of three or more
    # ([6]--[9] in IEEEtran), so do the same here.
    s = replace_cmd(s, "cite", lambda a: cite_list(sorted(int(cites[k.strip()]) for k in a.split(","))))
    s = replace_cmd(s, "ref", lambda a: labels[a])
    s = replace_cmd(s, "label", lambda a: "")
    s = replace_cmd(s, "textbf", lambda a: f"**{a}**")
    s = replace_cmd(s, "emph", lambda a: f"*{a}*")
    s = replace_cmd(s, "textit", lambda a: f"*{a}*")
    s = replace_cmd(s, "texttt", lambda a: f"`{a}`")
    s = replace_cmd(s, "textcolor", lambda c, a: a, nargs=2)
    s = replace_cmd(s, "url", lambda a: f"<{a}>")
    s = replace_cmd(s, "shortstack", lambda a: a.replace("\\\\", " "), opt=True)
    s = replace_cmd(s, "multirow", lambda a, b, c: c, nargs=3)
    s = re.sub(r"(\d)\\,(\d)", r"\1,\2", s)  # 3\,265 -> 3,265
    s = s.replace("\\,", " ").replace("\\ ", " ").replace("\\%", "%").replace("\\&", "&")
    s = s.replace("\\_", "_").replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = re.sub(r"(?<!\\)~", " ", s)
    s = s.replace("\\relax", "").replace("\\newblock", "")
    return s


def cite_list(nums):
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out += [f"[{nums[i]}]\u2013[{nums[j]}]"] if j - i >= 2 else [f"[{n}]" for n in nums[i:j + 1]]
        i = j + 1
    return ", ".join(out)


def protect_math(s, fn):
    """Apply fn to the text outside $...$ only (math is left for the Markdown renderer)."""
    parts = re.split(r"(\$[^$]*\$)", s)
    return "".join(p if p.startswith("$") else fn(p) for p in parts)


def text(s):
    s = expand_macros(s)
    s = protect_math(s, inline)
    # inside math: only expand macros and references (done above) and drop labels
    s = re.sub(r"\s*\n\s*", lambda m: "\n\n" if m.group(0).count("\n") > 1 else " ", s)
    return s.strip()


# ---------------------------------------------------------------- tables
def md_table(tex):
    body = tex[tex.index("\\toprule") + len("\\toprule"):tex.index("\\bottomrule")]
    body = body.replace("\\midrule", "")
    # resolve multi-line cells before splitting rows on \\
    body = replace_cmd(body, "shortstack", lambda x: x.replace("\\\\", " "), opt=True)
    body = replace_cmd(body, "multirow", lambda x, y, z: z, nargs=3)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    rows = [r.strip() for r in body.split("\\\\") if r.strip()]
    # a group header row (\multicolumn) is merged into the column header below it
    group = None
    if "\\multicolumn" in rows[0]:
        group = []
        for c in rows[0].split("&"):
            m = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}\s*$", c, re.S)
            group += [m.group(2).strip()] * int(m.group(1)) if m else [c.strip()]
        rows = rows[1:]
    cells = [[text(c.strip()) for c in r.split("&")] for r in rows]
    if group:
        cells[0] = [f"{text(g)} {h}".strip() for g, h in zip(group, cells[0])]
    width = max(len(r) for r in cells)
    cells = [r + [""] * (width - len(r)) for r in cells]
    lines = ["| " + " | ".join(cells[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in cells[1:]]
    return "\n".join(lines)


def caption_of(body):
    k = body.index("\\caption")
    cap, _ = group(body, body.index("{", k))
    return text(cap)


# ---------------------------------------------------------------- figures (standalone TikZ -> PNG)
STANDALONE = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\renewcommand{\sfdefault}{phv}%% Helvetica, the sans font of IEEEtran
\usepackage{amsmath,amssymb}
\usepackage{xcolor,graphicx}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,shapes,calc,fit,backgrounds,bending}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\usepgfplotslibrary{groupplots}
\input{%(gen)s/macros.tex}
\newcommand{\gen}[1]{%(gen)s/#1}
\newcommand{\figdir}{%(persons)s/}%% RSTPReid images of Fig. 1
\newcommand{\todo}[1]{\textcolor{red}{\textbf{[TODO: #1]}}}
\begin{document}
\setlength{\columnwidth}{%(cw)s}%% set after \begin{document}: standalone resets the widths
\setlength{\textwidth}{%(tw)s}%%
%(tikz)s
\end{document}
"""


def render_figure(tikz, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tex = os.path.join(tmp, "fig.tex")
        with open(tex, "w", encoding="utf-8") as f:
            f.write(STANDALONE % dict(gen=GEN, persons=PERSONS, cw=COLUMNWIDTH, tw=TEXTWIDTH, tikz=tikz))
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"figure {name} failed:\n" + r.stdout[-2000:])
        subprocess.run(["pdftoppm", "-r", "220", "-png", "-singlefile", "fig.pdf",
                        os.path.join(FIG_DIR, name)], cwd=tmp, check=True)
    return f"md/{name}.png"


# ---------------------------------------------------------------- body conversion
counters = {"section": 0, "subsection": 0}


def convert(src):
    s = strip_comments(src)
    # floats -> placeholders, converted separately
    floats = {}

    def each(env, fn):
        """Replace every env block in turn (indices are recomputed after each replacement)."""
        nonlocal s
        while True:
            blk = next(env_blocks(s, env), None)
            if blk is None:
                return
            a, b, body = blk
            s = s[:a] + fn(body) + s[b:]

    def stash(env):
        def fn(body):
            key = f"@@FLOAT{len(floats)}@@"
            floats[key] = (env, body)
            return "\n\n" + key + "\n\n"
        return fn

    for env in ("figure*", "figure", "table", "algorithm"):
        each(env, stash(env))

    def equation(body):
        lab = re.search(r"\\label\{([^}]*)\}", body)
        num = f" \\qquad ({labels[lab.group(1)]})" if lab else ""
        eq = expand_macros(re.sub(r"\\label\{[^}]*\}", "", body)).strip()
        return f"\n\n$$\n{eq}{num}\n$$\n\n"

    each("equation", equation)
    each("itemize", lambda body: "\n\n" + "\n".join(
        "- " + text(i.strip()) for i in body.split("\\item") if i.strip()) + "\n\n")

    def sec(title):
        counters["section"] += 1
        counters["subsection"] = 0
        return f"\n\n## {ROMAN[counters['section'] - 1]}. {title}\n\n"

    def subsec(title):
        counters["subsection"] += 1
        return f"\n\n### {chr(64 + counters['subsection'])}. {title}\n\n"

    s = replace_cmd(s, "section", sec)
    s = replace_cmd(s, "subsection", subsec)
    out = []
    for para in re.split(r"\n\s*\n", s):
        para = para.strip()
        if not para:
            continue
        if para.startswith(("#", "$$", "- ", "@@FLOAT")):
            out.append(para if not para.startswith(("#", "- ")) else protect_math(para, inline))
        else:
            out.append(text(para))
    md = "\n\n".join(out)
    for key, (env, body) in floats.items():
        md = md.replace(key, convert_float(env, body))
    return md


def md_algorithm(body):
    """algorithmic -> numbered blockquote lines (math stays inline for the Markdown renderer)."""
    alg = body[body.index("\\begin{algorithmic}") + len("\\begin{algorithmic}"):
               body.index("\\end{algorithmic}")]
    alg = re.sub(r"^\s*\[\d+\]", "", alg)
    toks = list(re.finditer(r"\\(REQUIRE|STATE|FOR|ENDFOR|RETURN)(?![A-Za-z])", alg))
    out, depth, n = [], 0, 0
    for i, t in enumerate(toks):
        rest = alg[t.end():toks[i + 1].start() if i + 1 < len(toks) else len(alg)].strip()
        name = t.group(1)
        if name == "REQUIRE":
            out.append("**Require:** " + text(rest))
            continue
        if name == "ENDFOR":
            depth -= 1
            line = "**end for**"
        elif name == "FOR":
            arg, _ = group(rest, rest.index("{"))
            line = "**for** " + text(arg.replace("\\TO", "**to**")) + " **do**"
        elif name == "RETURN":
            line = "**return** " + text(rest)
        else:
            line = text(rest)
        n += 1
        out.append(f"{n}: " + "&nbsp;" * 4 * depth + line)
        if name == "FOR":
            depth += 1
    return "\n".join("> " + line + "  " for line in out)


def convert_float(env, body):
    cap = caption_of(body)
    lab = re.search(r"\\label\{([^}]*)\}", body).group(1)
    if env == "table":
        tab = re.search(r"\\input\{\\gen\{([^}]*)\}\}", body).group(1)
        return f"**Table {labels[lab]}.** {cap}\n\n" + md_table(read(os.path.join(GEN, tab)))
    if env == "algorithm":
        return f"**Algorithm {labels[lab]}.** {cap}\n\n" + md_algorithm(body)
    # everything between \centering and \caption: colour and style definitions, \resizebox, TikZ
    k = body.index("\\centering") + len("\\centering")
    m = body.index("\\caption")
    path = render_figure(body[k:m], f"fig{labels[lab]}")
    return f"![Fig. {labels[lab]}]({path})\n\n**Fig. {labels[lab]}.** {cap}"


# ---------------------------------------------------------------- front matter and references
def front_matter():
    main = strip_comments(read(os.path.join(PAPER, "main.tex")))
    title_src, _ = group(main, main.index("{", main.index("\\title")))
    thanks = ""
    if "\\thanks" in title_src:
        k = title_src.index("\\thanks")
        thanks, _ = group(title_src, title_src.index("{", k))
        title_src = title_src[:k]
    names = re.search(r"\\IEEEauthorblockN\{([^}]*)\}", main).group(1)
    affs = re.findall(r"\\IEEEauthorblockA\{([^}]*)\}", main)
    abs_src = strip_comments(read(os.path.join(PAPER, "sections", "00_abstract.tex")))
    _, _, abstract = next(env_blocks(abs_src, "abstract"))
    _, _, keywords = next(env_blocks(abs_src, "IEEEkeywords"))
    kw = re.sub(r"[*{}]|\\textbf|\\textit", "", keywords).strip()
    lines = [f"# {text(title_src)}", "", text(names), ""]
    lines += [text(a) + "  " for a in affs]
    if thanks:
        lines += ["", f"> Funding: {text(thanks)}"]
    lines += ["", f"**Abstract** \u2014 {text(abstract)}", "", f"**Index Terms** \u2014 {kw}"]
    return "\n".join(lines)


def references():
    bbl = read(os.path.join(BUILD, "main.bbl"))
    body = bbl[bbl.index("\\bibitem"):bbl.index("\\end{thebibliography}")]
    items = re.split(r"\\bibitem\{([^}]*)\}", body)[1:]
    out = ["## References", ""]
    for key, entry in zip(items[0::2], items[1::2]):
        e = re.sub(r"\\BIBentry\w+", "", entry)
        e = re.sub(r"\\hskip[^\\]*\\relax", " ", e)
        e = text(e)
        e = re.sub(r"(?<!\\)[{}]", "", e)
        out.append(f"[{cites[key]}] {e}  ")
    return "\n".join(out)


def main():
    if os.path.isdir(FIG_DIR):
        shutil.rmtree(FIG_DIR)
    os.makedirs(FIG_DIR)
    main_tex = strip_comments(read(os.path.join(PAPER, "main.tex")))
    order = re.findall(r"\\input\{sections/(\d\d_\w+)\}", main_tex)
    parts = [
        "<!-- GENERATED by scripts/to_markdown.py from the LaTeX sources: a review copy only. "
        "Edit sections/*.tex, not this file. -->",
        front_matter(),
    ]
    for name in order:
        if name == "00_abstract":
            continue
        parts.append(convert(read(os.path.join(PAPER, "sections", name + ".tex"))))
    for title, body in re.findall(r"\\section\*\{([^}]*)\}\s*(.*?)\n\s*\n", main_tex, re.S):
        parts.append(f"## {title}\n\n{text(body)}")
    parts.append(references())
    md = re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts)) + "\n"
    leftover = sorted(set(re.findall(r"\\[A-Za-z]+", re.sub(r"\$[^$]*\$", "", re.sub(r"\$\$.*?\$\$", "", md, flags=re.S)))))
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print("wrote", OUT_MD, "and", sorted(os.listdir(FIG_DIR)))
    if leftover:
        print("WARNING: unconverted LaTeX commands outside math:", leftover)


if __name__ == "__main__":
    main()
