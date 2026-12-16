#!/usr/bin/env python3
"""Download the official sentence-segmentation-fixed 2WikiMultiHopQA release.

Requires Python 3.9+ and no third-party packages. Run from the repository root:
    python3 scripts/download_2wiki.py --output-dir data/2wiki
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import time
from typing import Iterator
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib


RELEASE = "data_ids_april7 (2021-04-07 sentence-segmentation fix)"
OFFICIAL_REPO = "https://github.com/Alab-NII/2wikimultihop"
URLS = (
    "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1",
    "https://dl.dropboxusercontent.com/s/ms2m13252h6xubs/data_ids_april7.zip",
)
CHUNK_SIZE = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, *, retries: int, timeout: int) -> None:
    """Resume only this URL's partial file; restart if Range is ignored."""
    source_key = hashlib.sha256(url.encode()).hexdigest()[:12]
    partial = target.with_name(f"{target.name}.{source_key}.part")
    for attempt in range(1, retries + 1):
        try:
            # An interruption can occur between receiving the ZIP and renaming it.
            if partial.is_file() and zipfile.is_zipfile(partial):
                partial.replace(target)
                return
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "gmemory-2wiki-downloader/1.0",
                       "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            print(f"Download attempt {attempt}/{retries}: {url}", flush=True)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)",
                                         response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset:
                        raise ValueError("server returned an inconsistent Content-Range")
                elif status == 200:
                    if offset:
                        print("Server ignored Range; restarting this download.", flush=True)
                    offset = 0
                else:
                    raise ValueError(f"unexpected HTTP status: {status}")
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError("received an HTML page instead of a ZIP archive")
                expected = response.headers.get("Content-Length")
                expected = int(expected) if expected is not None else None
                received = 0
                last_update = time.monotonic()
                with partial.open("ab" if offset else "wb") as output:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        output.write(chunk)
                        received += len(chunk)
                        if time.monotonic() - last_update >= 5:
                            print(f"  {(offset + received) / CHUNK_SIZE:.1f} MiB received",
                                  flush=True)
                            last_update = time.monotonic()
                if expected is not None and received != expected:
                    raise http.client.IncompleteRead(b"", expected - received)
            if not zipfile.is_zipfile(partial):
                # Do not resume an error page on the next attempt.
                partial.unlink()
                raise ValueError("download is not a complete ZIP archive")
            partial.replace(target)
            return
        except (urllib.error.URLError, http.client.HTTPException,
                TimeoutError, ConnectionError, ValueError) as exc:
            print(f"  {exc}", file=sys.stderr, flush=True)
            if attempt == retries:
                raise RuntimeError(f"download failed after {retries} attempts: {url}") from exc
            time.sleep(min(2 ** attempt, 10))


def iter_rows(path: Path) -> Iterator[dict]:
    """Read a JSON array incrementally, without loading the training set into RAM."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer, position, eof = "", 0, False

        def refill() -> None:
            nonlocal buffer, position, eof
            chunk = stream.read(CHUNK_SIZE)
            buffer = buffer[position:] + chunk
            position, eof = 0, not chunk

        def peek() -> str:
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer) or eof:
                    return buffer[position:position + 1]
                refill()

        if peek() != "[":
            raise ValueError(f"{path}: expected a JSON array")
        position += 1
        if peek() != "]":
            while True:
                while True:
                    try:
                        row, end = decoder.raw_decode(buffer, position)
                        break
                    except json.JSONDecodeError:
                        if eof:
                            raise
                        refill()
                if not isinstance(row, dict):
                    raise ValueError(f"{path}: expected a JSON object per example")
                position = end
                yield row
                token = peek()
                if token == "]":
                    break
                if token != ",":
                    raise ValueError(f"{path}: expected ',' or ']' after an example")
                position += 1
                peek()
        position += 1
        if peek():
            raise ValueError(f"{path}: unexpected content after the JSON array")


def title_key(title: str) -> str:
    return " ".join(title.replace("_", " ").casefold().split())


def validate_split(path: Path, split: str, seen: dict[str, str]) -> dict:
    types: Counter = Counter()
    count, invalid_support_count, invalid_support_ids = 0, 0, []
    for row in iter_rows(path):
        sample_id = row.get("_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"{path}: example {count} lacks a string _id")
        if sample_id in seen:
            raise ValueError(f"duplicate _id {sample_id}: {seen[sample_id]} / {split}")
        seen[sample_id] = split
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"{sample_id}: missing question")
        context = row.get("context")
        if not isinstance(context, list) or not context:
            raise ValueError(f"{sample_id}: missing context")
        sentence_counts: dict[str, int] = {}
        for paragraph in context:
            if (not isinstance(paragraph, list) or len(paragraph) != 2
                    or not isinstance(paragraph[0], str) or not paragraph[0].strip()
                    or not isinstance(paragraph[1], list) or not paragraph[1]
                    or not all(isinstance(s, str) for s in paragraph[1])):
                raise ValueError(f"{sample_id}: malformed context paragraph")
            key = title_key(paragraph[0])
            sentence_counts[key] = max(sentence_counts.get(key, 0), len(paragraph[1]))
        if split != "test":
            if not isinstance(row.get("answer"), str) or not row["answer"].strip():
                raise ValueError(f"{sample_id}: train/dev requires an answer")
            facts = row.get("supporting_facts")
            if not isinstance(facts, list) or not facts:
                raise ValueError(f"{sample_id}: train/dev requires supporting_facts")
            invalid_support = False
            for fact in facts:
                if (not isinstance(fact, list) or len(fact) != 2
                        or not isinstance(fact[0], str) or type(fact[1]) is not int):
                    raise ValueError(f"{sample_id}: malformed supporting fact")
                if not 0 <= fact[1] < sentence_counts.get(title_key(fact[0]), 0):
                    invalid_support = True
            if invalid_support:
                invalid_support_count += 1
                if len(invalid_support_ids) < 20:
                    invalid_support_ids.append(sample_id)
        types[str(row.get("type", "unknown"))] += 1
        count += 1
        if count % 10000 == 0:
            print(f"  Validated {split}: {count} examples", flush=True)
    if not count:
        raise ValueError(f"{path}: empty dataset")
    return {"file": f"raw/{path.name}", "examples": count, "sha256": sha256(path),
            "labeled": split != "test", "question_types": dict(sorted(types.items())),
            "invalid_support_examples": invalid_support_count,
            "invalid_support_ids_first20": invalid_support_ids}


def extract(archive: Path, output: Path, splits: list[str]) -> None:
    """Extract named files only, retaining the original JSON bytes and annotations."""
    with zipfile.ZipFile(archive) as source:
        files = {f"{split}.json" for split in splits}
        files.add("id_aliases.json")
        for name in sorted(files):
            matches = [info for info in source.infolist()
                       if not info.is_dir() and PurePosixPath(info.filename).name == name
                       and "__MACOSX" not in PurePosixPath(info.filename).parts]
            if not matches and name == "id_aliases.json":
                continue
            if len(matches) != 1:
                raise ValueError(f"expected exactly one {name} in {archive}; found {len(matches)}")
            info, target = matches[0], output / name
            if target.exists():
                checksum = 0
                with target.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                        checksum = zlib.crc32(chunk, checksum)
                if target.stat().st_size != info.file_size or checksum != info.CRC:
                    raise ValueError(f"existing file differs from the archive: {target}; "
                                     "move it aside or choose another --output-dir")
                print(f"Reusing {target}", flush=True)
                continue
            temporary = target.with_suffix(".json.part")
            print(f"Extracting {info.filename} -> {target}", flush=True)
            with source.open(info) as incoming, temporary.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, CHUNK_SIZE)
            temporary.replace(target)  # ZipExtFile checks CRC before publication.


MIRROR = "https://hf-mirror.com/datasets/xanhho/2WikiMultihopQA/resolve/main"
# Published Git LFS SHA-256 digests, checked independently of the download.
PARQUET = {
    "dev": (30056098, "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"),
    "train": (343395646, "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52"),
}


def fetch_parquet(directory, split, retries, timeout):
    import subprocess

    size, expected = PARQUET[split]
    path = directory / f"{split}.parquet"
    url = f"{MIRROR}/{path.name}"
    directory.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f"unexpected cached file: {path}")
        return path
    partial = path.with_suffix(".parquet.part")
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        print(f"{split}: {offset}/{size} bytes, attempt {attempt+1}/{retries}", flush=True)
        if offset < size:
            cmd = ["curl", "--fail", "--location", "--show-error", "--progress-bar",
                   "--connect-timeout", str(timeout), "--speed-limit", "1024",
                   "--speed-time", str(timeout), "--output", str(partial)]
            if offset:
                cmd.extend(["--continue-at", "-"])
            result = subprocess.run([*cmd, url])
            if result.returncode == 33 and offset:
                # Servers that ignore Range require a fresh request.
                result = subprocess.run([*cmd[:-2], url])
            if result.returncode:
                continue
        if partial.stat().st_size == size and sha256(partial) == expected:
            partial.replace(path)
            return path
        partial.unlink()
        print("Mirror file failed size/SHA-256 verification", file=sys.stderr)
    raise RuntimeError(f"could not download verified {url}")


def convert_parquet(path, target):
    import pyarrow.parquet as pq

    pending = target.with_suffix(".json.part")
    with pending.open("w", encoding="utf-8") as out:
        out.write("[")
        prefix = ""
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for row in batch.to_pylist():
                for key in ("context", "supporting_facts", "evidences"):
                    if isinstance(row.get(key), str):
                        row[key] = json.loads(row[key])
                out.write(prefix + json.dumps(row, ensure_ascii=False, allow_nan=False))
                prefix = ",\n"
        out.write("]\n")
    if target.exists() and sha256(target) != sha256(pending):
        raise ValueError(f"existing data differs from mirror: {target}. Use a separate output directory")
    pending.replace(target)


def mirror_data(output, retries, timeout):
    try:
        import pyarrow.parquet
    except ImportError as exc:
        raise RuntimeError("Mirror mode requires python -m pip install pyarrow") from exc
    if not shutil.which("curl"):
        raise RuntimeError("Mirror mode requires curl")
    seen, summary = {}, {}
    for split in PARQUET:
        source = fetch_parquet(output / "downloads", split, retries, timeout)
        target = output / "raw" / f"{split}.json"
        convert_parquet(source, target)
        summary[split] = validate_split(target, split, seen)
        summary[split].update(parquet_sha256=PARQUET[split][1], url=f"{MIRROR}/{source.name}")
        print(f"{split}: {summary[split]}", flush=True)
    manifest = {"dataset": "2WikiMultiHopQA", "release": "xanhho/2WikiMultihopQA (Parquet)",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "selected_split_ids_disjoint": True, "splits": summary}
    tmp = output / "download_manifest.json.part"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(output / "download_manifest.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/2wiki"))
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"),
                        default=["train", "dev"], help="default: train dev; test is unlabeled")
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--archive", type=Path, help="use an existing ZIP without network access")
    origin.add_argument("--mirror", action="store_true", help="Use verified xanhho train/dev via hf-mirror.com")
    origin.add_argument("--url", help="download an identical copy from a custom HTTP(S) URL")
    parser.add_argument("--sha256", help="optional expected SHA-256 of the ZIP")
    parser.add_argument("--retries", type=int, default=3, help="attempts per URL (default: 3)")
    parser.add_argument("--timeout", type=int, default=30, help="socket timeout in seconds")
    args = parser.parse_args(argv)
    if args.retries < 1 or args.timeout < 1:
        parser.error("--retries and --timeout must be positive")
    if args.sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        parser.error("--sha256 must contain 64 hexadecimal characters")
    if args.url and urllib.parse.urlparse(args.url).scheme not in {"http", "https"}:
        parser.error("--url must use HTTP or HTTPS")
    output = args.output_dir.expanduser().resolve()
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.mirror:
        if args.sha256 or set(args.splits) != {"train", "dev"}:
            parser.error("--mirror uses built-in hashes and train/dev only")
        mirror_data(output, args.retries, args.timeout)
        return 0
    archive = args.archive.expanduser().resolve() if args.archive else (
        output / "downloads" / "data_ids_april7.zip")
    used_url = None
    if args.archive:
        if not archive.is_file():
            raise ValueError(f"archive does not exist: {archive}")
    elif not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        for url in ([args.url] if args.url else URLS):
            try:
                download(url, archive, retries=args.retries, timeout=args.timeout)
                used_url = url
                break
            except RuntimeError:
                if args.url or url == URLS[-1]:
                    raise
                print("Trying the alternative official Dropbox endpoint.", flush=True)
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"not a ZIP archive: {archive}")
    archive_hash = sha256(archive)
    if args.sha256 and archive_hash != args.sha256.lower():
        raise ValueError(f"archive SHA-256 mismatch: actual={archive_hash}")
    splits = list(dict.fromkeys(args.splits))
    extract(archive, raw, splits)
    seen: dict[str, str] = {}
    summary = {}
    for split in splits:
        summary[split] = validate_split(raw / f"{split}.json", split, seen)
        print(f"{split}: {summary[split]['examples']} examples", flush=True)
        if summary[split]["invalid_support_examples"]:
            print(f"WARNING: {split} contains {summary[split]['invalid_support_examples']} "
                  "examples with supporting facts outside context. Original data retained; "
                  "see manifest and handle explicitly before experiments.", file=sys.stderr)
    manifest = {
        "dataset": "2WikiMultiHopQA", "release": RELEASE,
        "official_repository": OFFICIAL_REPO,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": {"path": str(archive), "sha256": archive_hash,
                    "download_url_this_run": used_url,
                    "input": "local_archive" if args.archive else (
                        "custom_url" if args.url else "official_dropbox"),
                    "candidate_urls": [] if args.archive else ([args.url] if args.url else list(URLS))},
        "splits": summary, "selected_split_ids_disjoint": True,
        "notes": ["Original JSON bytes preserved; no sampling, filtering or relabeling.",
                  "Public test has no gold answers/supporting facts; use labeled dev for evaluation.",
                  "A recorded SHA-256 identifies bytes; authenticity requires a trusted expected hash.",
                  "A 2Wiki-specific experiment adapter and scorer are still required."],
    }
    aliases = raw / "id_aliases.json"
    if aliases.is_file():
        manifest["id_aliases"] = {"file": "raw/id_aliases.json", "sha256": sha256(aliases)}
    temporary = output / "download_manifest.json.part"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "download_manifest.json")
    print(f"Ready: {raw}\nManifest: {output / 'download_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun the same command to resume the download.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
