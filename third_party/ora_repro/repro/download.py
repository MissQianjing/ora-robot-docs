"""Download only the listed BF16 snapshot, verify Git blobs and LFS SHA-256."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "bf16.json").read_text())
CHUNK = 16 << 20


def digest(path, entry):
    if "lfs" in entry:
        h = hashlib.sha256()
        expected = entry["lfs"]["sha256"]
    else:
        h = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return path.stat().st_size == entry["size"] and h.hexdigest() == expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, default=HERE.parent / ".cache/models/policy-bf16")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--small", action="store_true")
    args = p.parse_args()
    root = args.target
    root.mkdir(exist_ok=True, parents=True)
    entries = sorted(MANIFEST["siblings"], key=lambda e: e["size"])
    todo = []
    for entry in entries:
        name = entry["rfilename"]
        if name.startswith(".") or (args.small and name == "model.safetensors"):
            continue
        dest = root / name
        if dest.exists() and digest(dest, entry):
            print("verified", name, flush=True)
            continue
        if args.verify_only:
            raise ValueError(f"missing or corrupt {name}")
        todo.append(entry)

    def get(entry, start):
        name, size = entry["rfilename"], entry["size"]
        end = min(start + CHUNK, size) - 1
        part = root / f".{name}.{start}.part"
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        temp = part.with_suffix(".tmp")
        for i in range(5):
            revision = MANIFEST["sha"] if i % 2 == 0 else "main"
            url = f"{args.endpoint}/{MANIFEST['id']}/resolve/{revision}/{name}"
            cmd = [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "240",
                "--max-filesize",
                str(end - start + 1),
                "-o",
                str(temp),
            ]
            if size > CHUNK:
                cmd += ["-r", f"{start}-{end}"]
            if subprocess.call(cmd + [url]) == 0 and temp.stat().st_size == end - start + 1:
                temp.replace(part)
                return part
            time.sleep(2 + i)
        raise RuntimeError((name, start, end))

    with ThreadPoolExecutor(args.workers) as pool:
        for group in ([e for e in todo if e["size"] <= CHUNK * 2], [e for e in todo if e["size"] > CHUNK * 2]):
            futures = {pool.submit(get, e, s): e for e in group for s in range(0, e["size"], CHUNK)}
            for i, task in enumerate(as_completed(futures), 1):
                task.result()
                if i % 2 == 0 or i == len(futures):
                    print(time.strftime("%T"), i, "/", len(futures), flush=True)
            for e in group:
                dest = root / e["rfilename"]
                tmp = dest.with_suffix(".assembling")
                parts = [root / f".{dest.name}.{s}.part" for s in range(0, e["size"], CHUNK)]
                with tmp.open("wb") as f:
                    for part in parts:
                        f.write(part.read_bytes())
                if not digest(tmp, e):
                    raise ValueError(f"checksum mismatch for {dest}, remove invalid parts before retry")
                tmp.replace(dest)
                for part in parts:
                    part.unlink()
                print("verified", dest, flush=True)


if __name__ == "__main__":
    main()
