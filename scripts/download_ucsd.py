"""Download the UCSD Anomaly Detection dataset (about 740 MB) and unpack UCSD Ped2 into data/.

    python scripts/download_ucsd.py

Dataset: Mahadevan, Li, Bhalodia, Vasconcelos, "Anomaly Detection in Crowded Scenes", CVPR 2010.
http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm  (for research use; it is not stored in this repo)
"""

import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"


def main():
    out = Path("data")
    out.mkdir(exist_ok=True)
    archive = out / "UCSD_Anomaly_Dataset.tar.gz"
    if any(out.rglob("UCSDped2")):
        print("UCSD Ped2 is already in data/")
        return
    if not archive.exists():
        print(f"Downloading {URL}")

        def report(blocks, block_size, total):
            done = blocks * block_size
            if total > 0:
                sys.stdout.write(f"\r{min(100, done * 100 // total)}%  ({done // 2**20} of {total // 2**20} MB)")
                sys.stdout.flush()

        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, part, report)
        part.rename(archive)
        print()
    print("Unpacking UCSD Ped2...")
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if "UCSDped2" in m.name]
        tar.extractall(out, members=members)
    print("Done. You can delete data/UCSD_Anomaly_Dataset.tar.gz to save space.")


if __name__ == "__main__":
    main()
