# VietBase

Small Vietnamese embedding model that still works when people type without diacritics. Runs on CPU, 34 MB as INT8.

[Model](https://huggingface.co/TyronNA96/vietbase-embedding-v1) · [Try it in your browser](https://huggingface.co/spaces/TyronNA96/vietbase-demo)

![Right document ranked first, by typing style. No diacritics: VietBase 89%, e5-small 13%. Abbreviations: 92% and 76%. Mixed styles: 89% and 83%. Standard Vietnamese: 88% and 86%. Conversational: 93% and 97%.](assets/typing-styles.png)

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("TyronNA96/vietbase-embedding-v1")
vectors = model.encode(["muc phat nong do con xe may"])
```

This repo has the search benchmark and the typo generator. Training code is not here yet.

## Benchmark

488 questions over 3,000 Vietnamese legal documents. Each question has one document marked as right. 179 of them are vague on purpose (no year or province), so other documents may fit too.

```bash
pip install -r requirements.txt
python eval.py TyronNA96/vietbase-embedding-v1
python eval.py intfloat/multilingual-e5-small --query-prefix "query: " --doc-prefix "passage: "
```

Right document ranked first:

| | VietBase v1 | e5-small |
|---|---|---|
| 388 questions | 0.894 | 0.719 |
| 100 held-back questions | 0.850 | 0.670 |
| Typed without diacritics (70 of the 388) | 0.871 | 0.129 |

If you add diacritics back with a ViT5 model first, e5-small gets 0.843 on the 388 questions and 0.771 on the 70 typed without diacritics. On Zalo's legal questions that setup beats VietBase. Details are in the [model card](https://huggingface.co/TyronNA96/vietbase-embedding-v1).

These are the full-precision weights that `eval.py` loads. The chart above is the 34 MB INT8 file, so its numbers differ slightly.

`data/queries.tsv` has 388 questions that were used during development. `data/queries_heldout.tsv` has 100 that were not. AI drafted the questions and I reviewed them (only the doubtful ones in the 100), so they are not real search logs. You can help fix that: try the [demo](https://huggingface.co/spaces/TyronNA96/vietbase-demo) and send in what you typed.

If you train on Vietnamese legal text, leave out the documents listed in `data/corpus.parquet`.

## Typo generator

Strips diacritics, abbreviates, leaves raw Telex keys, adds keyboard slips. Used on the training queries.

```bash
python typos.py "Đề nghị các phòng ban gửi báo cáo trước ngày 20."
```

## License

Code, questions and model weights: Apache-2.0. Documents in `data/corpus.parquet` come from [vietnamese-legal-documents](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents), CC BY 4.0, split into chunks.

Some abbreviations come from [ViSoLex](https://github.com/HaDung2002/visolex), MIT, see `LICENSE-visolex`.
