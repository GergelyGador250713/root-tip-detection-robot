"""Check that a folder or git repository is safe to publish.

Run before every push to the public repository (`uv run check-public`). It reports:

- binary files (anything that isn't UTF-8 text) anywhere except `models/root_unet.pt` and
  `docs/`, and by type: images and documents outside `docs/`, model and data files other than
  `models/root_unet.pt`, notebooks, archives, tables, videos and `.env` files;
- files over 15 MB, and `docs/` files the README doesn't name (every published figure is
  listed in the README with its origin);
- secrets (GitHub tokens, API keys, private keys);
- the words in `.public-check.local`, an untracked file with one word per line (names and
  identifiers that must never be published), in file names and file contents.

For a git repository the same file rules apply to every file the history ever held, and the
history's text (every diff, message, author and committer) is searched for secrets and words.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from root_tip_robot import PROJECT_ROOT

LOCAL_FILE = ".public-check.local"
MAX_BYTES = 15_000_000
SKIPPED_DIRS = {".venv", ".git", "data", "outputs", "__pycache__", ".pytest_cache"}
IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".tif", ".tiff", ".bmp", ".webp", ".svg", ".pdf", ".eps"}
MODELS = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".npy", ".npz", ".pkl", ".pickle", ".joblib", ".h5",
          ".hdf5", ".keras", ".bin", ".tflite", ".pb"}
NEVER = {".ipynb", ".zip", ".tar", ".gz", ".tgz", ".7z", ".rar", ".bz2", ".xz", ".csv", ".tsv", ".db", ".parquet",
         ".feather", ".xlsx", ".xls", ".mp4", ".mov", ".avi"}
ALLOWED_MODEL = "models/root_unet.pt"
# A match must not touch a letter or digit on either side, so `_` and `-` separate words and
# long hex strings (hashes in uv.lock) don't give false hits.
EDGE_BEFORE, EDGE_AFTER = r"(?<![a-z0-9])", r"(?![a-z0-9])"
SECRET_PATTERNS = [(name, re.compile(EDGE_BEFORE + pattern)) for name, pattern in [
    ("GitHub token", r"gh[pousr]_[a-z0-9]{36}"),
    ("GitHub token", r"github_pat_[a-z0-9_]{20,}"),
    ("API key", r"sk-[a-z0-9_-]{20,}"),
    ("private key", r"-----begin [a-z ]*private key-----"),
]]


def load_local_patterns(root):
    """The words in root/.public-check.local, lower-cased, without comments and blank lines."""
    path = Path(root) / LOCAL_FILE
    if not path.exists():
        return []
    lines = (line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def _files(root):
    """Paths (relative, with /) of the files to publish: git's tracked files, or a folder walk."""
    if (root / ".git").exists():
        return [name for name in _git(root, "ls-files", "-z").decode("utf-8").split("\0") if name]
    files = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS and not d.endswith(".egg-info")]
        rel = Path(folder).relative_to(root)
        files += [(rel / name).as_posix() for name in names if name != LOCAL_FILE]
    return sorted(files)


def _word_patterns(local_patterns):
    return [(word, re.compile(EDGE_BEFORE + re.escape(word) + EDGE_AFTER)) for word in local_patterns]


def _text_problems(where, text, words):
    text = text.lower()
    problems = [f"{where}: contains a {name}" for name, pattern in SECRET_PATTERNS if pattern.search(text)]
    problems += [f"{where}: contains '{word}' from {LOCAL_FILE}" for word, pattern in words if pattern.search(text)]
    return problems


def _as_text(data):
    """The file's text, or None if it is binary (a NUL byte, or not valid UTF-8)."""
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _path_problems(name, size, words):
    """Problems from a file's path and size alone."""
    path = Path(name)
    suffix = path.suffix.lower()
    problems = []
    if any(part == ".env" or part.startswith(".env.") or part.endswith(".env") for part in path.parts):
        problems.append(f"{name}: environment files are never published")
    if suffix in NEVER:
        problems.append(f"{name}: {suffix} files are never published")
    if suffix in IMAGES and not name.startswith("docs/"):
        problems.append(f"{name}: images and documents are published only under docs/")
    if suffix in MODELS and name != ALLOWED_MODEL:
        problems.append(f"{name}: the only model or data file allowed is {ALLOWED_MODEL}")
    if size > MAX_BYTES:
        problems.append(f"{name}: larger than {MAX_BYTES // 1_000_000} MB")
    problems += [f"{name}: its name contains '{word}' from {LOCAL_FILE}" for word, pattern in words
                 if pattern.search(name.lower())]
    return problems


def _content_problems(name, data, words):
    """Problems from a file's content: binary files outside the allowed places, secrets, words."""
    text = _as_text(data)
    if text is None:
        if name != ALLOWED_MODEL and not name.startswith("docs/"):
            return [f"{name}: binary files are published only as {ALLOWED_MODEL} or under docs/"]
        return []
    return _text_problems(name, text, words)


def _history_blobs(root):
    """(path, content) of every file version the history holds, on any branch."""
    blobs = {}
    for line in _git(root, "rev-list", "--objects", "--all").decode("utf-8").splitlines():
        sha, _, path = line.partition(" ")
        if path:
            blobs.setdefault(sha, path)
    if not blobs:
        return []
    out = subprocess.run(["git", "cat-file", "--batch"], cwd=root, check=True, capture_output=True,
                         input="".join(f"{sha}\n" for sha in blobs).encode()).stdout
    files, at = [], 0
    while at < len(out):
        header_end = out.index(b"\n", at)
        sha, kind, size = out[at:header_end].decode().split()
        start = header_end + 1
        if kind == "blob":
            files.append((blobs[sha], out[start:start + int(size)]))
        at = start + int(size) + 1
    return files


def _history_problems(root, words):
    problems = []
    for path, data in _history_blobs(root):
        problems += [f"history: {p}" for p in _path_problems(path, len(data), words) + _content_problems(path, data, words)]
    log = _git(root, "log", "--all", "-p", "--diff-merges=first-parent", "--format=%an%n%ae%n%cn%n%ce%n%B")
    problems += _text_problems("history", log.decode("utf-8", errors="replace"), words)
    return sorted(set(problems), key=problems.index)


def _named_in(readme, path):
    """Whether readme names `path` in full (optionally as ./path), not as part of a longer path."""
    return re.search(rf"(?<![\w./-])(?:\./)?{re.escape(path)}(?![\w/-]|\.\w)", readme) is not None


def find_problems(root, local_patterns, history=True):
    """Everything in root (a folder or git repository) that must not be published, as messages."""
    root = Path(root)
    readme_path = root / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    words = _word_patterns(local_patterns)
    problems = []
    for name in _files(root):
        data = (root / name).read_bytes()
        problems += _path_problems(name, len(data), words) + _content_problems(name, data, words)
        if name.startswith("docs/") and not _named_in(readme, name):
            problems.append(f"{name}: not named in README.md (list every published figure and its origin)")
    if history and (root / ".git").exists():
        problems += _history_problems(root, words)
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=PROJECT_ROOT, help="folder or repository to check")
    parser.add_argument("--no-history", action="store_true", help="skip the git history")
    args = parser.parse_args()
    words = load_local_patterns(args.path)
    if not words:
        print(f"note: no {LOCAL_FILE} in {args.path}: only the generic rules were checked", file=sys.stderr)
    if args.no_history or not (args.path / ".git").exists():
        print("note: the git history was not checked", file=sys.stderr)
    problems = find_problems(args.path, words, history=not args.no_history)
    for problem in problems:
        print(problem)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
