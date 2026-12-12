"""Verify package files, report navigation, source fingerprints and the 180-file results."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import zipfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else streamed_sha(stream)


def streamed_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def local(root, rel):
    path = (root / rel).resolve()
    if path == ROOT or ROOT not in path.parents or not path.is_file():
        raise ValueError(f"Missing or external file: {rel}")
    return path


def check_file(root, rel, expected):
    path = local(root, rel)
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")
    return path


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"href", "src"} and value:
                self.targets.append(value)
            if key == "id":
                self.ids.add(value)


def check_links(report, index):
    parser = Links()
    parser.feed(report.read_text(encoding="utf-8"))
    parser.close()
    linked = []
    for value in parser.targets:
        parts = urlsplit(value)
        if parts.scheme == "file":
            raise ValueError(f"Machine-specific report link: {value}")
        if parts.scheme or parts.netloc:
            continue
        if not parts.path:
            if parts.fragment and unquote(parts.fragment) not in parser.ids:
                raise ValueError(f"Missing HTML anchor: {value}")
            continue
        resolved = local(report.parent, unquote(parts.path))
        linked.append(resolved)
        if resolved == report and parts.fragment and parts.fragment not in parser.ids:
            raise ValueError(f"Missing report section: {value}")
    if len(linked) != index["local_href_occurrences"] or len(set(linked)) != index["unique_targets"]:
        raise ValueError("The report snapshot and its navigation index disagree")
    return len(linked)


def check_markdown(path):
    fenced = False
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.lstrip().startswith(('```', '~~~')):
            fenced = not fenced
            continue
        if fenced:
            continue
        for match in re.finditer(r'\]\((?:<([^>]+)>|([^\s)]+))\)', line):
            parts = urlsplit(match.group(1) or match.group(2))
            if parts.scheme or parts.netloc or not parts.path:
                continue
            target = (path.parent / unquote(parts.path)).resolve()
            if not target.exists() or (target != ROOT and ROOT not in target.parents):
                raise ValueError(f'Broken Markdown link: {path.relative_to(ROOT)} -> {parts.path}')


def verify():
    manifest = read_json(ROOT / "MANIFEST.json")["files"]
    for rel, entry in manifest.items():
        path = check_file(ROOT, rel, entry["sha256"])
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"File length changed: {rel}")
        if path.suffix.lower() == '.md':
            check_markdown(path)
    index = read_json(ROOT / "reference/source-index.json")
    for entry in index["source_index"]:
        path = check_file(ROOT, entry["copy"], entry["sha256"])
        if "json_receipts" in entry:
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() or len(archive.namelist()) != entry["json_receipts"]:
                    raise ValueError(f"Damaged per-file evidence: {path}")
    report = check_file(ROOT / "report", "SRSA冻结权重47目标分析.html", index["portable_html_sha256"])
    links = check_links(report, index)
    upstream = ROOT / "evaluation/vendor"
    for entry in read_json(upstream / "UPSTREAM.json")["files"]:
        check_file(upstream, entry["path"], entry["sha256"])
    upstream = ROOT / "inference/vendor"
    for path, expected in read_json(upstream / "source.json")["sha256"].items():
        check_file(upstream, path, expected)
    for entry in read_json(ROOT / "experiments/statistics/sources.json"):
        check_file(ROOT / "experiments/statistics", entry["file"], entry["installed_sha256"])
    backend = ROOT / "reference/assets/SRSA-16k-离线推理.zip"
    with zipfile.ZipFile(backend) as archive:
        if archive.testzip():
            raise ValueError(f"Damaged backend: {backend}")
    from evaluation.summarize import summaries
    from inference.api import methods, Scorer
    table, sources, vus = summaries()
    catalog = methods()
    # The evidence matrix (results/per_file.csv) now also carries six experiment-3
    # controlled configurations (C, C_first, D, F_record, G_window_*). Those use
    # dedicated input transforms in experiments/controlled and are not callable
    # through the generic inference API. Every callable report method must still
    # have exactly one score column; extra columns are checked by summaries()
    # against results/methods.csv, including their code hashes and evidence paths.
    callable_ids = {key for key in catalog if key.startswith("m_")}
    if not callable_ids.issubset(set(table.index)):
        raise ValueError("A callable method is missing from the evidence matrix")
    for key, row in catalog.items():
        if Scorer(row["alias"]).method_id != key:
            raise ValueError(f"Alias mismatch: {key}")
    print(f"{len(manifest)} file fingerprints, {links} local HTML links, {len(table)} report methods")
    print(f"{len(catalog)} callable configurations, {len(sources)} sources, submitted VUS-PR {vus:.4%}")


if __name__ == "__main__":
    verify()
