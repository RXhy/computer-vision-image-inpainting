"""Unduh bobot LaMa (big-lama, TorchScript, ~206 MB) ke weights/. Bobot tidak di-commit ke repo."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
SHA256 = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"
DST = Path(__file__).resolve().parent.parent / "weights" / "big-lama.pt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    if DST.exists() and sha256(DST) == SHA256:
        print("sudah ada:", DST)
    else:
        DST.parent.mkdir(parents=True, exist_ok=True)
        print("mengunduh", URL)
        urllib.request.urlretrieve(URL, DST)
        assert sha256(DST) == SHA256, "checksum tidak cocok, unduh ulang"
        print("selesai:", DST)
