"""Download two pinned public artifacts. No ticket data leaves this machine."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BASE = ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41/")
FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}

def fetch():
    Path("models").mkdir(exist_ok=True)
    for name, expected in FILES.items():
        target = Path("models") / Path(name).name
        if target.exists() and sha256(target.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(BASE + name, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum failed for {name}")
        target.write_bytes(data)

if __name__ == "__main__":
    fetch()
