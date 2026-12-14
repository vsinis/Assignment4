"""Download Caltech-101 and extract the images to data/101_ObjectCategories/.

Run once with: python download_data.py
Source: https://data.caltech.edu/records/mzrjq-6wc02 (CC BY 4.0)
"""

import hashlib
import io
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip"
MD5 = "3138e1922a9193bfa496528edbbc45d0"
DATA_DIR = Path(__file__).parent / "data"
TARGET = DATA_DIR / "101_ObjectCategories"


def main():
    if TARGET.exists():
        print(f"{TARGET} already exists, nothing to do")
        return

    print("Downloading Caltech-101 (137 MB)...")
    # The server refuses urllib's default user agent.
    request = urllib.request.Request(URL, headers={"User-Agent": "caltech101-download/1.0"})
    with urllib.request.urlopen(request) as response:
        archive = response.read()
    if hashlib.md5(archive).hexdigest() != MD5:
        raise SystemExit("The checksum does not match; run the script again")

    # The zip holds the images as a tar.gz. Extract to a temporary folder first,
    # so that an interrupted run does not leave an incomplete dataset behind.
    print("Extracting...")
    partial = DATA_DIR / "partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        name = next(
            n for n in z.namelist()
            if n.endswith("101_ObjectCategories.tar.gz") and "__MACOSX" not in n
        )
        with z.open(name) as f, tarfile.open(fileobj=f, mode="r:gz") as tar:
            tar.extractall(partial, filter="data")
    (partial / "101_ObjectCategories").rename(TARGET)
    shutil.rmtree(partial)

    folders = [d for d in TARGET.iterdir() if d.is_dir()]
    images = list(TARGET.glob("*/*.jpg"))
    print(f"{len(images)} images in {len(folders)} folders in {TARGET}")


if __name__ == "__main__":
    main()
