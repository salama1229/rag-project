# Streamlit Community Cloud

1. Open [Community Cloud](https://share.streamlit.io/) and sign in with the GitHub account that owns this project.
2. Choose Create app and select GitHub. Use `salama1229/rag-project`, branch `main`, and `src/app.py`.
3. Choose Python 3.12 in advanced settings. Leave secrets empty for the public retrieval demo. Select an available URL and deploy.
4. Verify the recorded museum example and 71.48% Hit@5. In live search submit the same question and inspect the ranked passages and JSON. The first search downloads multilingual E5. Allow time for the model to load.
5. For optional generation, configure `GEMINI_API_KEY` and optionally `GEMINI_MODEL` as top-level Streamlit secrets. Use a model enabled for your account. Anyone with access to generation can consume your quota. Restrict access before enabling it. Keep credentials out of Git.

If the examples work but search fails, check the Cloud logs for memory limits or model download errors. Keep the index and passage CSV from the same build. Restart the app after replacing them. The app uses the bundled data and does not rebuild the index on startup.

## Optional Gemini configuration

In **Advanced settings → Secrets**, replace the example values with your own. Omit the second line to use the default model.

```toml
GEMINI_API_KEY = "your-key-here"
GEMINI_MODEL = "your-enabled-model-id"
```

## Troubleshooting

| Symptom | Check |
|---|---|
| Import fails at `from dotenv import load_dotenv` | Confirm the deployed branch includes `python-dotenv` in the root [requirements.txt](../requirements.txt). Check the installation log and reboot after fixing dependencies. |
| The generation checkbox is disabled | Verify the secret name and save it at the top level. Search works without it. |
| Search works but generation fails | Check the model ID, key access and quota. The ranked passages remain available. |
| Metrics appear different after a rebuild | The [README](../README.md#results) describes the bundled evaluation. Compare your new CSVs with those on GitHub. |
