# Arabic Question Answering with RAG

Ask a question in Arabic and inspect the passages that support an answer. The Streamlit app uses **multilingual E5** to encode questions, **FAISS** to rank passages and, optionally, **Gemini** to write an answer in Arabic.

> Machine Learning II · Ali Omar · Omar Alaa · Amre Khaled

[Explore the app](#explore-the-app) · [Results](#results) · [Run locally](#run-locally) · [Deploy on Streamlit](#deploy-on-streamlit-community-cloud) · [Architecture](architecture.md)

![Streamlit Search tab showing a recorded Egyptian Arabic question about the Cairo Citadel and its reference title](assets/app.png)

## Explore the app

Try the opening question in **Search → Recorded examples**.

> إيه هي المتاحف اللي موجودة بقلعة صلاح الدين؟

The reference passage ranked second for this question. Try **Live search** with one passage, then five, and compare the titles. The English interface keeps Arabic questions, passages and answers in Arabic.

| Feature | What you can do | Gemini key |
|---|---|---|
| Recorded examples | Browse 20 saved answers, check the reference title and rank, download JSON | No |
| Live search | Rank 1–10 passages, expand the text and scores, download JSON | No |
| Live answers | Select the Gemini checkbox before searching to generate an answer from the passages | Yes |
| Results | Compare retrieval depth, inspect dialect groups and download both evaluation CSVs | No |
| How it works and Limits | Review the pipeline, coverage and privacy guidance | No |

## Results

The [retrieval evaluation](data/retrieval_evaluation.csv) covers 2,633 questions. Hit@K counts queries with any relevant passage in the first K positions. MRR@K averages reciprocal rank, counting misses as zero.

| K | Hit@K | MRR@K |
|---:|---:|---:|
| 1 | 47.44% | 0.4744 |
| 3 | 65.29% | 0.5530 |
| 5 | 71.48% | 0.5671 |
| 10 | 79.07% | 0.5773 |

In a separate recorded sample of 20 questions, 18 retrieved the reference at K=5 and two answers reported insufficient information. Mean BERTScore F1 was 0.6566 against reference passages. These comparisons cannot establish factual accuracy. The human scoring column is blank.

<details>
<summary>View the retrieval chart in Streamlit</summary>

![Hit rate and mean reciprocal rank at retrieval depths 1, 3, 5 and 10](assets/results.png)

</details>

## Run locally

Use Python 3.12 in a virtual environment.

```bash
git clone https://github.com/salama1229/rag-project.git
cd rag-project
python -m pip install -r requirements.txt
python -m streamlit run src/app.py
```

Open [localhost:8501](http://localhost:8501). Recorded examples read the bundled CSV files. The first live search downloads [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small). The FAISS index is already included.

For optional answers, set `GEMINI_API_KEY` in a local `.env` file. Use `GEMINI_MODEL` to override the default model. Keep credentials out of Git.

## Deploy on Streamlit Community Cloud

In [Community Cloud](https://share.streamlit.io/), choose **Create app** and connect GitHub.

| Setting | Value |
|---|---|
| Repository | `salama1229/rag-project` |
| Branch | `main` |
| Main file path | `src/app.py` |
| Python version | `3.12` |

Leave Secrets empty for search and recorded examples. For live generation, follow the [deployment guide](docs/DEPLOYMENT.md). Anyone with access to generation can consume the owner's API quota.

## Repository structure

| Path | Purpose |
|---|---|
| [src/app.py](src/app.py) | Streamlit entry point for local and cloud use |
| [.streamlit/config.toml](.streamlit/config.toml) | Streamlit theme |
| [src/retrieval.py](src/retrieval.py) | Query encoding and passage ranking |
| [src/generation.py](src/generation.py) | Arabic prompt and Gemini client |
| [data/](data/) | Passage corpus, embeddings, FAISS index and benchmark outputs |
| [tests/](tests/) | Streamlit interface tests |
| [docs/](docs/) | Deployment and troubleshooting |

## Reproduce and test

The [source](src/) reads the bundled [data](data/). To rebuild from [ArabicRAGB](https://huggingface.co/datasets/HeshamHaroon/ArabicRAGB), run `python -m src.download_data` then `python -m src.build_index`. This replaces local index and retrieval outputs. Install requirements-dev.txt for `python -m src.evaluate_generation`, which uses API quota and replaces the generation CSV.

Run `python -m unittest discover -s tests` for [UI tests](tests/) with simulated live retrieval. The public demo can run without Gemini.

## Limitations

Search covers only the indexed passages. A high similarity score can still lead to an incomplete answer. Check the passage text before relying on a claim. When you enable generation, the app sends your question and the retrieved passages to Gemini. Avoid sensitive information.

## Team

Ali Omar · Omar Alaa · Amre Khaled

## Acknowledgements

The project uses [ArabicRAGB](https://huggingface.co/datasets/HeshamHaroon/ArabicRAGB) for Arabic retrieval, [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) for embeddings and [FAISS](https://github.com/facebookresearch/faiss) for similarity search.
