"""Download the pinned official ModelScope snapshot and verify its file hashes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

MODEL = "Qwen/Qwen3-ASR-1.7B"
REVISION = "d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec"
ROOT = Path(__file__).resolve().parent
DEST = ROOT / "models" / "Qwen3-ASR-1.7B"
BASE = f"https://modelscope.cn/api/v1/models/{MODEL}"
NAMES = {
    "chat_template.json", "config.json", "generation_config.json", "merges.txt",
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    "model.safetensors.index.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
}


def download(entry):
    target = DEST / entry["Path"]
    if target.exists() and target.stat().st_size == entry["Size"]:
        with target.open("rb") as source:
            existing_digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                existing_digest.update(chunk)
            if existing_digest.hexdigest() == entry["Sha256"]:
                print(f"Verified existing {target.name}", flush=True)
                return
    params = urllib.parse.urlencode({"Revision": REVISION, "FilePath": entry["Path"]})
    request = urllib.request.Request(BASE + "/repo?" + params, headers={"User-Agent": "qwen-asr-service/0.1"})
    digest = hashlib.sha256()
    size = 0
    next_report = 256 * 1024 * 1024
    print(f"Downloading {target.name}: {entry['Size']} bytes", flush=True)
    with urllib.request.urlopen(request, timeout=90) as response, target.with_suffix(target.suffix + ".part").open("wb") as output:
        while chunk := response.read(4 * 1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if size >= next_report:
                print(f"{target.name}: {size}/{entry['Size']}", flush=True)
                next_report += 256 * 1024 * 1024
    if size != entry["Size"] or digest.hexdigest() != entry["Sha256"]:
        raise RuntimeError(f"Size or SHA-256 mismatch: {target.name}")
    target.with_suffix(target.suffix + ".part").replace(target)
    print(f"SHA-256 verified: {target.name}", flush=True)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode({"Revision": REVISION, "Recursive": "true"})
    with urllib.request.urlopen(BASE + "/repo/files?" + query, timeout=30) as response:
        manifest = json.load(response)
    if manifest.get("Success") is not True:
        raise RuntimeError("ModelScope did not return a successful file manifest")
    entries = [entry for entry in manifest["Data"]["Files"] if entry["Path"] in NAMES]
    if {entry["Path"] for entry in entries} != NAMES:
        raise RuntimeError("The pinned model snapshot is missing expected files")
    if any(not isinstance(entry["Size"], int) or len(entry["Sha256"]) != 64 for entry in entries):
        raise RuntimeError("Invalid size/hash metadata in the model manifest")
    (DEST / "download-manifest.json").write_text(json.dumps({"model": MODEL, "revision": REVISION, "files": entries}, indent=2), encoding="utf-8")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, entries))
    print("COMPLETE: all model files downloaded and SHA-256 verified", flush=True)
