# Arabic question answering with retrieval-augmented generation

Explore Arabic questions across dialects, inspect ranked passages and optionally ask Gemini to answer from the retrieved evidence. The Streamlit demo opens with a recorded Egyptian Arabic question about the museums at the Cairo Citadel.

> Machine Learning II · Ali Omar · Omar Alaa · Amre Khaled

[Deployment guide](docs/DEPLOYMENT.md) · [Architecture](architecture.md) · [Recorded examples](data/generation_evaluation.csv)

## Results

The [retrieval evaluation](data/retrieval_evaluation.csv) covers 2,633 questions. Hit@K counts queries with any relevant passage in the first K positions. MRR@K averages reciprocal rank, counting misses as zero.

| K | Hit@K | MRR@K |
|---:|---:|---:|
| 1 | 47.44% | 0.4744 |
| 3 | 65.29% | 0.5530 |
| 5 | 71.48% | 0.5671 |
| 10 | 79.07% | 0.5773 |

In a separate recorded sample of 20 questions, 18 retrieved the reference at K=5 and two answers reported insufficient information. Mean BERTScore F1 was 0.6566 against reference passages. These comparisons cannot establish factual accuracy. The human scoring column is blank.

## Explore the app

| Tab | What to try |
|---|---|
| Search | Switch between recorded examples and live search, choose 1–10 passages and download JSON |
| Results | Compare retrieval depth, inspect dialect groups and download both CSV files |
| How it works | Follow Arabic normalization, E5 encoding and FAISS ranking |
| Limits | Review coverage, model and privacy limitations |

## Run locally

From a Python 3.12 virtual environment in the repository root run

```bash
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

Recorded examples require no API key. Live search downloads [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) on first use. Set GEMINI_API_KEY and GEMINI_MODEL in a local .env for optional generation. When selected, the question and retrieved passages go to Gemini. Check the evidence before using an answer.

## Reproduce and test

The [source](src/) reads the bundled [data](data/). To rebuild from [ArabicRAGB](https://huggingface.co/datasets/HeshamHaroon/ArabicRAGB), run `python -m src.download_data` then `python -m src.build_index`. This replaces local index and retrieval outputs. Install requirements-dev.txt for `python -m src.evaluate_generation`, which uses API quota and replaces the generation CSV.

Run `python -m unittest discover -s tests` for [UI tests](tests/) with simulated live retrieval. The public demo can run without Gemini.
