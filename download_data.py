"""Download the NSL-KDD dataset into the data/ folder."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
Path("data").mkdir(exist_ok=True)

for name in ["KDDTrain+.txt", "KDDTest+.txt"]:
    urlretrieve(URL + name.replace("+", "%2B"), f"data/{name}")
    print("Downloaded", name)