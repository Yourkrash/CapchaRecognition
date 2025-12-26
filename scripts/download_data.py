from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

DATASET_ZIP_URL = (
    "https://github.com/ovftank/zing-captcha-dataset/archive/refs/heads/main.zip"
)


def download_and_extract(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        zip_path = tmp_dir_path / "dataset.zip"
        urlretrieve(DATASET_ZIP_URL, zip_path)  # nosec B310 (trusted public URL)

        extract_dir = tmp_dir_path / "extracted"
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

        candidates = list(extract_dir.glob("**/samples"))
        if not candidates:
            raise FileNotFoundError("Could not find 'samples/' in downloaded archive")

        samples_dir = candidates[0]
        png_paths = sorted(samples_dir.glob("*.png"))
        if not png_paths:
            raise FileNotFoundError("No .png files found in samples/")

        for png_path in png_paths:
            shutil.copy2(png_path, output_dir / png_path.name)


def main() -> None:
    # argparse is запрещён по условиям; используем fire
    import fire

    def _run(output_dir: str) -> None:
        download_and_extract(Path(output_dir))

    fire.Fire(_run)


if __name__ == "__main__":
    main()
