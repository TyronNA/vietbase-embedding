"""Search 3,000 Vietnamese legal documents with typed questions and report how often the right one comes first.

    python eval.py TyronNA96/vietbase-embedding-v1
    python eval.py intfloat/multilingual-e5-small --query-prefix "query: " --doc-prefix "passage: "
    python eval.py TyronNA96/vietbase-embedding-v1 --queries data/queries_heldout.tsv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).parent / "data"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--queries", default=str(DATA / "queries.tsv"))
    ap.add_argument("--query-prefix", default="")
    ap.add_argument("--doc-prefix", default="")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    corpus = pq.read_table(DATA / "corpus.parquet", columns=["id", "chunks"]).to_pylist()
    owner = np.array([d for d, r in enumerate(corpus) for _ in r["chunks"]])
    chunks = [c for r in corpus for c in r["chunks"]]
    row = {r["id"]: d for d, r in enumerate(corpus)}
    with open(a.queries, encoding="utf-8") as f:
        queries = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    model = SentenceTransformer(a.model)
    model.max_seq_length = 512

    def encode(texts, prefix):
        return model.encode([prefix + t for t in texts], batch_size=a.batch, normalize_embeddings=True,
                            show_progress_bar=len(texts) > 1000)

    scores = encode([q["query"] for q in queries], a.query_prefix) @ encode(chunks, a.doc_prefix).T

    # A document scores as its best chunk.
    ranks = []
    for s, q in zip(scores, queries):
        best = np.full(len(corpus), -np.inf)
        np.maximum.at(best, owner, s)
        ranks.append(int((best > best[row[q["doc_id"]]]).sum()) + 1)

    groups = defaultdict(list)
    for r, q in zip(ranks, queries):
        groups["all"].append(r)
        groups[q["style"]].append(r)
    print(f"{'style':16}{'n':>5}{'top 1':>8}{'top 10':>8}")
    for name, r in groups.items():
        r = np.array(r)
        print(f"{name:16}{len(r):5}{(r == 1).mean():8.3f}{(r <= 10).mean():8.3f}")


if __name__ == "__main__":
    main()
