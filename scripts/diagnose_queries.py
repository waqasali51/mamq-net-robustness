"""Why the consistency loss is applied to centred queries: how much do MFAM queries depend on the image?

Usage (repo root): python scripts/diagnose_queries.py [--run A_baseline] [--n 16]
Writes results/tables/query_diagnosis.md (+ .csv); other runs get a _<run> suffix.

For n CASIAv1 images it compares the Q1..Q4 embeddings (16 queries per level) of
  (a) a clean and a heavily degraded view (x0.5 rescale + JPEG QF50) of the same image, and
  (b) clean views of two different images,
as raw cosine and after subtracting the mean query over the n clean views.
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from mamqx.data import ForgeryDataset, load_list  # noqa: E402
from mamqx.evaluate import DATA_ROOT, LISTS, load_run  # noqa: E402


def queries(model, items, cond):
    ds = ForgeryDataset(items, condition=cond)
    b = [ds[i] for i in range(len(items))]
    x, m, e = (torch.stack([z[k] for z in b]).cuda() for k in ("image", "mask", "edge_mask"))
    with torch.no_grad():
        return [q.float() for q in model(x, m, e)["queries"]]


def offdiag_cos(a, b=None):
    b = a if b is None else b
    c = F.cosine_similarity(a[:, None], b[None], dim=-1).mean(-1)
    return c[~torch.eye(len(a), dtype=torch.bool, device=c.device)].mean().item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_baseline")
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    model, _ = load_run(Path("runs") / a.run)
    model.eval()
    items = load_list(LISTS / "casia1.json", DATA_ROOT)[::60][:a.n]
    qc, qh = queries(model, items, "clean"), queries(model, items, "social_heavy")
    rows = []
    for i, (c, h) in enumerate(zip(qc, qh), 1):
        mu = c.mean(0, keepdim=True)
        rows.append({"level": f"Q{i}", "dim": c.shape[-1],
                     "raw: same image clean vs heavy": F.cosine_similarity(c, h, dim=-1).mean().item(),
                     "raw: different images": offdiag_cos(c),
                     "centred: same image clean vs heavy": F.cosine_similarity(c - mu, h - mu, dim=-1).mean().item(),
                     "centred: different images": offdiag_cos(c - mu),
                     "centred/raw norm": ((c - mu).norm(dim=-1) / c.norm(dim=-1)).mean().item()})
    df = pd.DataFrame(rows)
    out = Path("results/tables"); out.mkdir(parents=True, exist_ok=True)
    stem = "query_diagnosis" if a.run == "A_baseline" else f"query_diagnosis_{a.run}"
    df.to_csv(out / f"{stem}.csv", index=False)
    md = (f"Cosine similarity of MFAM query embeddings ({a.run}, {len(items)} CASIAv1 images; heavy = ×0.5 + JPEG QF50). "
          "Raw queries of different images are more alike than two views of one image, so a raw cosine loss carries "
          "almost no signal; after centring, the image-specific parts of the two views agree only weakly.\n\n"
          + df.to_markdown(index=False, floatfmt=".4f"))
    (out / f"{stem}.md").write_text(md + "\n", encoding="utf-8")
    print(md)
