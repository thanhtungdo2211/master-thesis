# paper/results — manifest

Owned by the training/results session. The writing session reads these files and never edits them.
Every number in the paper must come from a file listed here (CLAUDE.md rule).
Source run directories are in `data/runs/` (gitignored); these are copies.

## Paper protocol ("cosine protocol")

LoRA r=4, alpha=8 on q,k,v,out_proj of both CLIP ViT-B/16 encoders (491,520 trainable params, 1.875 MB fp32 uplink per client per round), SDM loss, 25 rounds x 1 local epoch, batch 64, AdamW lr 1e-4, weight decay 0.02, temperature 0.02, server-side cosine LR per round with 3 warmup rounds and min ratio 0.01, all clients every round, seed 42, AMP, 384x128 images, 77 text tokens.

FL: a fresh AdamW per client per round (stateless clients), FedAvg weighted by n_k (the number of captions).
Centralized ("-true"): 1 client and `--persistent_optimizer`, so one AdamW lives for the whole run.

Report the **last round (round 25)** as the headline number. `best.pt` is chosen on the test set, so "best" values are test-set peeking. Only mention them as such.

## Main runs (cosine protocol)

| File prefix | Dataset | Partition | Clients | Rounds | Status |
|---|---|---|---|---|---|
| `B5c_` | RSTPReid | camera (non-IID) | 15 | 25 | done 2026-12-07; resumed once after a disconnect at round 4 (log is clean) |
| `B3_` | RSTPReid | IID (random images) | 15 | 25 | done 2026-12-07; resumed once at round 7; args identical to B5c except the partition, no duplicate rows |
| `C1true_` | RSTPReid | centralized | 1 | **20** (not 25) | done; cosine horizon is 20 epochs, so "same LR trajectory as FL" holds for ICFG only. Configured for 20 epochs: do not call it stopped early |
| `I5_` | ICFG-PEDES | camera (non-IID) | 15 | 25 | done; eval every 5 rounds |
| `I3_` | ICFG-PEDES | IID (random images) | 15 | 25 | done; eval every 5 rounds |
| `IC1true_` | ICFG-PEDES | centralized | 1 | 25 | done; eval every 5 rounds |

Files per run: `<prefix>log.csv` has the per-round mean client loss, R@1, R@5, R@10, mAP, mINP, cumulative uplink in MB, elapsed seconds and lr. Rounds without an eval have empty metric cells. `<prefix>client_loss.csv` has each client's mean local training-batch loss for each round. This is not the fit of the global model, and its level is not comparable across partitions, because SDM's value depends on batch composition. `<prefix>args.json` has the full configuration.

## Ablation / side runs (NOT the main protocol, all RSTPReid, seed 42)

| File | What | Difference from the protocol |
|---|---|---|
| `B5_v1_log.csv` | FL camera, **constant LR** 1e-4 | code before the LR schedule existed; 50 rounds planned, logged to 34, eval every 5 (last eval round 30) |
| `B5_v2_log.csv`, `B5_v2_client_loss.csv` | rerun of v1 with the same seed, constant LR | logged to round 21, eval every 5. The v1/v2 pair measures run-to-run noise (GPU nondeterminism) |
| `B5c_r8_log.csv`, `B5c_r8_args.json` | FL camera, LoRA **r=8** alpha 16 (983,040 params) | **schedule break**: rounds 1–19 used a 50-round cosine horizon, then it was resumed with a 35-round horizon (LR 7.43e-5 at r19, 4.56e-5 at r20). Do not use it for claims about convergence or the number of rounds |
| `C1true_infonce_*` | centralized, **InfoNCE** (CLIP diagonal ITC, ignores pid) | 30 epochs cosine (stopped at 27) |
| `C1true_mpce_*` | centralized, **MPCE** loss | 30 epochs cosine |

Only use these for loss, rank or LR-schedule observations, and state the difference in protocol.

## Partition statistics

| File | Content |
|---|---|
| `partition_stats.json` | RSTPReid camera: 15 clients, 18,505 images, 3,701 IDs, CV 0.851 |
| `partition_stats_rstp_iid15.json` | RSTPReid IID15: 1,233–1,234 images per client, 570 steps per round |
| `partition_stats_icfg_camera.json` | ICFG-PEDES camera: 190–8,095 images per client, CV 1.060 |
| `partition_stats_icfg_iid15.json` | ICFG-PEDES IID15: 2,311–2,312 images per client |

FedAvg-weighted local steps per client per round, computed as sum(n_k * floor(n_k/64)) / sum(n_k) from the round-1 rows of client_loss.csv:

| Run | Value |
|---|---|
| B5c | 66.0 |
| B3 | 38.0 |
| I5 | 76.3 |
| I3 | 36.0 |

Total steps per round:

| Run | Value |
|---|---|
| B5c | 571 |
| B3 | 570 |
| I5 | 534 |
| I3 | 540 |

## External reference

`irra_rstp_configs.yaml`, `irra_rstp_train_log.txt`: our own IRRA run on RSTPReid with full fine-tuning, sdm+id+mlm, lr 1e-5, 60 epochs. Use it as a reference point only, never as the centralized baseline.
