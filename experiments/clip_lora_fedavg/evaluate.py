"""Text-to-image retrieval evaluation: R@1/5/10, mAP, mINP.

Evaluates the GLOBAL model on the centralized test split (RSTPReid: 200
identities, ICFG-PEDES/CUHK-PEDES: 1,000), never per-client.
"""

import torch
from torch.utils.data import DataLoader

from .data import EvalImageDataset, EvalTextDataset


@torch.no_grad()
def extract_features(
    model,
    test_items,
    root,
    transform,
    tokenizer,
    text_len,
    device,
    batch_size=128,
    num_workers=2,
):
    model.eval()

    img_ds = EvalImageDataset(test_items, root, transform)
    txt_ds = EvalTextDataset(test_items, tokenizer, text_len)
    img_dl = DataLoader(img_ds, batch_size=batch_size, num_workers=num_workers)
    txt_dl = DataLoader(txt_ds, batch_size=batch_size, num_workers=num_workers)

    ifeats, ipids = [], []
    for b in img_dl:
        f = model.get_image_features(pixel_values=b["pixel_values"].to(device))
        ifeats.append(F_normalize(f).cpu())
        ipids.append(b["pid"])

    tfeats, tpids = [], []
    for b in txt_dl:
        f = model.get_text_features(
            input_ids=b["input_ids"].to(device),
            attention_mask=b["attention_mask"].to(device),
        )
        tfeats.append(F_normalize(f).cpu())
        tpids.append(b["pid"])

    return (torch.cat(ifeats), torch.cat(ipids), torch.cat(tfeats), torch.cat(tpids))


def F_normalize(x):
    return x / x.norm(dim=-1, keepdim=True)


def compute_metrics(text_feat, text_pid, img_feat, img_pid, chunk_size=1024):
    """Query = text, gallery = image.

    Queries are ranked in chunks of `chunk_size` rows: every metric is a per-query
    quantity, so chunking gives the same numbers as ranking the full matrix while
    peak memory stays O(chunk_size x n_gallery). The full Nt x Ni matrix does not
    fit in RAM for ICFG-PEDES (19,848 x 19,848, ~13 GB with the argsort/cumsum copies).
    """
    text_feat, img_feat = text_feat.float(), img_feat.float()
    n_query, n_gallery = text_feat.shape[0], img_feat.shape[0]
    ranks = torch.arange(1, n_gallery + 1, dtype=torch.float32).view(1, -1)
    ks = (1, 5, 10)

    hits = {k: 0.0 for k in ks}
    ap_sum, inp_sum, n_with_pos = 0.0, 0.0, 0
    for s in range(0, n_query, chunk_size):
        sim = text_feat[s : s + chunk_size] @ img_feat.t()  # [chunk, Ni]
        idx = sim.argsort(dim=1, descending=True)
        matches = (img_pid[idx] == text_pid[s : s + chunk_size].view(-1, 1)).float()
        cum = matches.cumsum(dim=1)

        # CMC: hit if any positive within the top k
        for k in ks:
            hits[k] += (cum[:, k - 1] > 0).double().sum().item()

        # mAP (queries without a positive contribute AP = 0)
        n_rel = matches.sum(dim=1)
        ap = (cum / ranks * matches).sum(dim=1) / n_rel.clamp(min=1)
        ap_sum += ap.double().sum().item()

        # mINP: n_rel / rank of the hardest (last) positive; queries without a
        # positive are skipped
        has_pos = n_rel > 0
        hardest = n_gallery - 1 - matches.flip(dims=[1]).argmax(dim=1)
        inp = n_rel / (hardest + 1).float()
        inp_sum += inp[has_pos].double().sum().item()
        n_with_pos += int(has_pos.sum().item())

    recalls = {f"R@{k}": hits[k] / n_query * 100 for k in ks}
    recalls["mAP"] = ap_sum / n_query * 100
    recalls["mINP"] = (inp_sum / n_with_pos * 100) if n_with_pos else 0.0
    return recalls


@torch.no_grad()
def evaluate(
    model,
    test_items,
    root,
    transform,
    tokenizer,
    text_len,
    device,
    batch_size=128,
    num_workers=2,
):
    i_f, i_p, t_f, t_p = extract_features(
        model,
        test_items,
        root,
        transform,
        tokenizer,
        text_len,
        device,
        batch_size,
        num_workers,
    )
    return compute_metrics(t_f, t_p, i_f, i_p)
