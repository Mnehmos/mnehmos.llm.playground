"""Reassemble the model and optimizer checkpoint from the numbered restart parts."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("destination",type=Path)
args=p.parse_args()
root=Path(__file__).resolve().parent
manifest=json.loads((root/"manifest.json").read_text())
payload="".join((root/name).read_text().strip() for name in manifest["parts"])
binary=gzip.decompress(base64.b64decode(payload,validate=True))
assert hashlib.sha256(binary).hexdigest()==manifest["checkpoint_sha256"]
with args.destination.open("xb") as f:
    f.write(binary)
