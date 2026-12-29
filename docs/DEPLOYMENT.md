# Streamlit Community Cloud deployment

The public deployment is a research-first dashboard with actual aggregate Colab measurements and dataset statistics. The Q&A tab uses a small, reviewed real Amazon-PQA educational excerpt (12 products, 68 bilingual rows) and the trained character-level TF-IDF model. Full customer data and neural weights remain private. See [data notice](../demo/DATA_NOTICE.md).

| Setting | Value |
|---|---|
| Repository | `nazmulh0/ProductSense-AI` |
| Branch | `main` |
| Main file | `demo/app.py` |
| Dependencies | `demo/requirements.txt` |
| Python | 3.12 (recommended) |
| API keys / secrets | Optional `GROQ_API_KEY` for difficult-question normalization (not required for TF-IDF) |
| Public URL | [psense-ai.streamlit.app](https://psense-ai.streamlit.app/) |

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that administers the repository.
2. Choose **Create app**, select the GitHub repository and enter the configuration above.
3. Select Python 3.12 under Advanced settings, if needed, and deploy.
4. Verify the Research overview and Dataset analysis tabs, then test English and Bengali questions in Try Q&A. The Q&A matches source questions; the original answer-only retrieval metric is not a Q&A accuracy claim.

Official documentation: [Deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [Dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

For the full private research app, use the workflow in [RUNBOOK.md](../RUNBOOK.md). Do not add full customer records or private neural weights to the public Git repository. Run `PRODUCTSENSE_DATA_PATH=data/processed/bilingual.csv streamlit run demo/app.py` to use your full prepared data locally with the simpler UI. The public Q&A tab also offers a session-only CSV upload (data sent to the Streamlit server, not published to Git). The public app is CPU-only and requires no runtime model downloads.

Set the optional `GROQ_API_KEY` in Streamlit Community Cloud **Advanced settings → Secrets** (or a local ignored `.streamlit/secrets.toml`). The query and, only for the vetted public excerpt, already-public source questions may be sent to the external service. Private records and answer text are not sent; answers remain retrieved dataset evidence. Local matching and common Banglish normalization remain available without the API. Outbound normalization attempts are capped at 12/minute and 200/day per running application process to limit public-demo usage.
