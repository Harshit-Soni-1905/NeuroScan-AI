"""
NeuroScan AI - Dataset Download Script
Downloads the Jun Cheng Figshare Brain Tumor Dataset (Article ID: 1512427).
Preserves raw archives in data/raw/archives/ and extracts .mat files to data/raw/mat_files/.
"""

import os
import sys
import json
import zipfile
import urllib.request
from pathlib import Path

ARTICLE_ID = "1512427"
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
ARCHIVES_DIR = RAW_DIR / "archives"
MAT_FILES_DIR = RAW_DIR / "mat_files"

def fetch_article_metadata():
    print(f"Fetching metadata from Figshare API: {API_URL}")
    req = urllib.request.Request(API_URL, headers={"User-Agent": "NeuroScan-Dataset-Downloader"})
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data

def download_file_with_progress(url, dest_path, expected_size=None):
    if dest_path.exists():
        actual_size = dest_path.stat().st_size
        if expected_size and actual_size == expected_size:
            print(f"File already exists and size matches ({actual_size / (1024*1024):.2f} MB): {dest_path.name}")
            return
        else:
            print(f"File exists but size mismatch ({actual_size} vs expected {expected_size}). Re-downloading: {dest_path.name}")
            dest_path.unlink()

    print(f"Downloading {dest_path.name} from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "NeuroScan-Dataset-Downloader"})

    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out_file:
        total_length = resp.headers.get("content-length")
        total_bytes = int(total_length) if total_length else expected_size or 0
        downloaded = 0
        chunk_size = 1024 * 1024

        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            if total_bytes > 0:
                percent = (downloaded / total_bytes) * 100
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_bytes / (1024 * 1024)
                sys.stdout.write(f"\r  [{percent:5.1f}%] {mb_downloaded:.1f} MB / {mb_total:.1f} MB")
            else:
                mb_downloaded = downloaded / (1024 * 1024)
                sys.stdout.write(f"\r  {mb_downloaded:.1f} MB downloaded")
            sys.stdout.flush()
    print("\nDownload complete.")

def extract_archive(zip_path, extract_to):
    print(f"Extracting {zip_path.name} into {extract_to}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.infolist():
            filename = os.path.basename(member.filename)
            if not filename:
                continue
            target_path = extract_to / filename
            if not target_path.exists():
                with z.open(member) as source, open(target_path, "wb") as target:
                    target.write(source.read())

def main():
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    MAT_FILES_DIR.mkdir(parents=True, exist_ok=True)

    meta = fetch_article_metadata()
    files = meta.get("files", [])

    for item in files:
        name = item["name"]
        size = item["size"]
        download_url = item["download_url"]

        if name.endswith(".zip"):
            dest = ARCHIVES_DIR / name
            download_file_with_progress(download_url, dest, expected_size=size)
            extract_archive(dest, MAT_FILES_DIR)
        else:
            dest = RAW_DIR / name
            download_file_with_progress(download_url, dest, expected_size=size)

    extracted_mat_files = list(MAT_FILES_DIR.glob("*.mat"))
    print(f"\nVerification:")
    print(f"Total .mat files extracted: {len(extracted_mat_files)}")
    print(f"Location: {MAT_FILES_DIR}")

if __name__ == "__main__":
    main()
