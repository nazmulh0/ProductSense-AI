"""Download only the chosen official Amazon-PQA subsets; no credentials required."""
import argparse
import shutil
import urllib.request
from pathlib import Path

CATEGORIES = ("monitors", "smartwatches")
BASE = "https://amazon-pqa.s3.amazonaws.com/"

def download(category, output):
    path = output / f"amazon_pqa_{category}.json"
    if path.exists() and path.stat().st_size > 0:
        print(f"Found {path}; use a fresh directory to redownload.")
        return
    partial = path.with_suffix(".json.part")
    url = BASE + path.name
    print(f"Downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "ProductSense-AI-academic"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as f:
        if response.geturl().split(":")[0] != "https":
            raise RuntimeError("Refusing non-HTTPS redirect")
        shutil.copyfileobj(response, f, length=1024 * 1024)
    if partial.stat().st_size == 0:
        raise ValueError("Empty response")
    with partial.open("r", encoding="utf-8-sig") as f:
        if not f.read(4096).lstrip().startswith(("[", "{")):
            raise ValueError("Download does not look like JSON")
    partial.replace(path)
    print(f"Saved {path}: {path.stat().st_size:,} bytes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        download(category, args.output)
