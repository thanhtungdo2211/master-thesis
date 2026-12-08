# Paper: FL + PEFT (LoRA) + CLIP for Text-Based Person Search

## Rules
- Never invent numbers. All results come from paper/results/*.csv (manifest: paper/results/README.md).
- Every \cite key must exist in paper/refs.bib. Add new entries only via
  latex-document-skill's fetch_bibtex.sh (DOI/arXiv), never from memory. Exception: a
  paper without a DOI may take its BibTeX from the official proceedings page (PMLR,
  NeurIPS, MLSys, ICLR, CVF). DBLP and OpenReview block automated access.
- Numbers of other papers (Table III) live in paper/fjcai2027/data/published_results.csv,
  each row with its source (paper version, table), checked against the PDF.
- When describing the method, verify against experiments/clip_lora_fedavg/ code
  (main.py, federated.py, lora.py, loss.py, data.py, config.py): code is ground truth.
- Compile (FJCAI 2027 paper): cd paper/fjcai2027 && latexmk -pdf -outdir=build main.tex
  (needs the vntex `vietnam` package). paper/main.tex is the old progress report.

## Core facts
- Claim: first work combining FL + PEFT + CLIP + TBPS (re-check arXiv before writing "first").
- Setup: RSTPReid + ICFG-PEDES, each with camera non-IID (15 clients, feature/domain skew,
  not label skew), IID15 and centralized controls. Protocol: paper/results/README.md.
- LoRA r=4 on Q,K,V,O in both CLIP ViT-B/16 encoders; ~0.49M trainable params,
  ~1.9 MB uplink/round/client.
- Loss: SDM only (ID loss incompatible with FedAvg; MLM head too expensive).
- Baseline: IRRA "Baseline (CLIP-ViT-B/16)" = full CLIP fine-tuning with InfoNCE
  (IRRA CVPR 2023, Sec. 4.1, Tables 2-3): 54.05 R@1 on RSTPReid, 56.74 on ICFG-PEDES.