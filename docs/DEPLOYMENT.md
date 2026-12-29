# Streamlit Community Cloud deployment

The public deployment uses the original fictional catalogue rather than private Amazon-PQA text or research weights. Results shown in the Research tab are verified aggregate measurements from the separate Colab experiment.

| Setting | Value |
|---|---|
| Repository | `nazmulh0/ProductSense-AI` |
| Branch | `main` |
| Main file | `demo/app.py` |
| Dependencies | `demo/requirements.txt` |
| Python | 3.12 (recommended) |
| API keys / secrets | None |
| Public URL | [psense-ai.streamlit.app](https://psense-ai.streamlit.app/) |

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that administers the repository.
2. Choose **Create app**, select the GitHub repository and enter the configuration above.
3. Select Python 3.12 under Advanced settings, if needed, and deploy.
4. Verify the public app responds to both English and Bengali questions, and that the Research tab distinguishes actual benchmark metrics from demo inference.

Official documentation: [Deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [Dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

For the full private research app, use the workflow in [RUNBOOK.md](../RUNBOOK.md). Do not add protected dataset files or private weights to the public Streamlit repository. The public app is deliberately CPU-only and requires no runtime model downloads.
