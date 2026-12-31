"""Re-use the checked range downloader with the public Qwen base manifest."""

import json
import sys
from pathlib import Path

from repro import download

if __name__ == "__main__":
    download.MANIFEST = json.loads(Path(__file__).with_name("base.json").read_text())
    if "--target" not in sys.argv:
        sys.argv.extend(["--target", ".cache/models/qwen-base"])
    download.main()
