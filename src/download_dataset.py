from pathlib import Path
from urllib.request import urlretrieve
import zipfile

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "coco2017"

DATA_DIR.mkdir(exist_ok=True)

urls = [
    "http://images.cocodataset.org/zips/val2017.zip",
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
]

for url in urls:
    filename = url.split("/")[-1]
    zip_path = DATA_DIR / filename

    print(f"Downloading {filename}...")
    urlretrieve(url, zip_path)

    print(f"Extracting {filename}...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(DATA_DIR)

    zip_path.unlink()

print("Датасет завантажено")