"""Download the safetensors release directly, with child-only proxy overrides."""

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

BASE = "https://www.modelscope.cn/api/v1/models/LLM-Research/Meta-Llama-3.1-8B-Instruct/repo"
TARGET = Path(__file__).resolve().parents[1] / "data/models/Meta-Llama-3.1-8B-Instruct"
OPTIONS = [
    "curl",
    "-q",
    "--noproxy",
    "*",
    "--proto",
    "=https",
    "--proto-redir",
    "=https",
    "-fsSL",
    "--connect-timeout",
    "20",
    "--retry",
    "4",
    "--speed-limit",
    "1024",
    "--speed-time",
    "90",
]
ENV = {
    k: v
    for k, v in os.environ.items()
    if k.lower() not in {"http_proxy", "https_proxy", "no_proxy", "all_proxy"}
}
ENV["NO_PROXY"] = "*"


def download(item):
    name = item["Path"]
    dest = TARGET / name
    partial = dest.with_name(name + ".part")
    p = dest if dest.exists() else partial
    if not dest.exists() and (not p.exists() or p.stat().st_size < item["Size"]):
        url = BASE + "?" + urlencode({"Revision": "master", "FilePath": name})
        subprocess.run([*OPTIONS, "-C", "-", "-o", str(p), url], check=True, env=ENV)
    with p.open("rb") as f:
        if (
            p.stat().st_size != item["Size"]
            or hashlib.file_digest(f, "sha256").hexdigest() != item["Sha256"].lower()
        ):
            raise ValueError("file verification failed " + name)
    if p != dest:
        p.replace(dest)
    print("verified", name, item["Size"], flush=True)


if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        subprocess.check_output([*OPTIONS, BASE + "/files?Revision=master&Recursive=true"], env=ENV)
    )
    index = {f["Path"]: f for f in manifest["Data"]["Files"]}
    names = [
        "LICENSE",
        "USE_POLICY.md",
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ] + [f"model-{n:05d}-of-00004.safetensors" for n in range(1, 5)]
    (TARGET / "download.json").write_text(json.dumps([index[n] for n in names], indent=2))
    print("direct HTTPS, proxies disabled for download only", flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(download, [index[n] for n in names]))
    assert set(
        json.loads((TARGET / "model.safetensors.index.json").read_text())["weight_map"].values()
    ) == set(names[-4:])
    print("verified all files, parent proxy settings unchanged")
