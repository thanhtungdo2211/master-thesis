# FJCAI 2027 templates

| File | What it is | Use |
|---|---|---|
| `FJCAI2027_Template_LaTeX.tex`, `IEEEtran.cls`, `ex.jpg` | **Official** template from https://fjcai.vn/resources/FJCAI2027-Template.zip (downloaded 2026-12-06; the zip also holds an MS Word version, not copied). `\documentclass[9pt, conference, a4paper, compsocconf]{IEEEtran}`, fixed geometry, FJCAI 2027 header (Đà Nẵng, 8-9/4/2027). | **Base of the paper.** The conference requires this template unchanged (margins, header/footer). |
| `lab_skeleton_FJCAI2026.tex` | Lab's skeleton from the **2026** edition (Cần Thơ, 27-28/3/2026): different class options and header, a placeholder title, funding `\thanks`, keywords and bibliography from another paper, plus the supervisors' writing guidance in Vietnamese comments. | Borrow the author block and the per-section writing guidance only. Do not use its preamble/header. |

Both need the `vietnam` package (vntex) to compile: on Ubuntu/WSL `sudo apt install texlive-lang-other`, or compile on Overleaf.
