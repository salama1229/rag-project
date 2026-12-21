from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "HeshamHaroon/ArabicRAGB"
DATA_DIR = Path("./ArabicRAGB")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID} to {DATA_DIR.resolve()} ...")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )

    print("\nDownload completed! Files:")
    for path in sorted(DATA_DIR.rglob("*")):
        if path.is_file() and ".cache" not in path.parts:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f" - {path.relative_to(DATA_DIR)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
