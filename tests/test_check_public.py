import os
import subprocess
from pathlib import Path

from root_tip_robot.check_public import find_problems, load_local_patterns, main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args, email="test@example.com"):
    """Run git in repo, ignoring the user's global and system git settings (signing, hooks, templates)."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    env_args = ["-c", "user.name=Test", "-c", f"user.email={email}"]
    subprocess.run(["git", *env_args, *args], cwd=repo, check=True, capture_output=True, env=env)


def make_repo(tmp_path, files, email="test@example.com"):
    """A git repository in tmp_path with `files` ({path: text or bytes}) in one commit."""
    git(tmp_path, "init", "-q")
    write(tmp_path, files)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "first", email=email)
    return tmp_path


def write(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")


def test_clean_repo_has_no_problems(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/a.py": "x = 1\n"})
    assert find_problems(repo, local_patterns=[]) == []


def test_image_outside_docs_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "img/x.png": b"\x89PNG"})
    assert any("img/x.png" in p for p in find_problems(repo, []))


def test_notebook_and_env_are_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "a.ipynb": "{}", ".env": "A=1\n"})
    problems = find_problems(repo, [])
    assert any("a.ipynb" in p for p in problems) and any(".env" in p for p in problems)


def test_model_file_allowed_only_at_models_root_unet(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "models/root_unet.pt": b"\x00\x01",
                                "models/other.pt": b"\x00\x01"})
    problems = find_problems(repo, [])
    assert not any(p.startswith("models/root_unet.pt") for p in problems)
    assert any(p.startswith("models/other.pt") for p in problems)


def test_docs_file_must_be_named_in_readme(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "![demo](docs/a.gif)\n", "docs/a.gif": b"GIF89a",
                                "docs/b.gif": b"GIF89a"})
    problems = find_problems(repo, [])
    assert not any("docs/a.gif" in p for p in problems) and any("docs/b.gif" in p for p in problems)


def test_local_pattern_in_file_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/a.py": "name = 'SecretClient'\n"})
    assert any("src/a.py" in p for p in find_problems(repo, ["secretclient"]))


def test_pattern_next_to_underscore_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/a.py": "path = 'abc_26.png'\n"})
    assert find_problems(repo, ["abc"]) != []


def test_pattern_inside_hex_is_not_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "uv.lock": 'hash = "sha256:9fa7319bc17e"\n'})
    assert find_problems(repo, ["7319"]) == []


def test_local_pattern_in_deleted_history_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/a.py": "name = 'SecretClient'\n"})
    (repo / "src/a.py").write_text("name = 'someone'\n", encoding="utf-8")
    git(repo, "commit", "-q", "-am", "second")
    problems = find_problems(repo, ["secretclient"])
    assert not any(p.startswith("src/a.py") for p in problems)
    assert any(p.startswith("history: src/a.py") for p in problems)


def test_local_pattern_in_author_email_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n"}, email="me@secretclient.example")
    assert any("history" in p for p in find_problems(repo, ["secretclient"]))


def test_github_token_is_flagged(tmp_path):
    token = "gho_" + "A1b2C3d4E5" * 3 + "F6g7H8"
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/a.py": f"token = '{token}'\n"})
    assert find_problems(repo, []) != []


def test_large_file_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "![big](docs/big.gif)\n", "docs/big.gif": b"\x00" * 16_000_000})
    assert any("big.gif" in p for p in find_problems(repo, []))


def test_folder_without_git_is_walked(tmp_path):
    write(tmp_path, {"README.md": "# demo\n", ".venv/x.png": b"x", "outputs/x.png": b"x", "img/x.png": b"x",
                     ".public-check.local": "secretclient\n"})
    problems = find_problems(tmp_path, ["secretclient"], history=False)
    assert len(problems) == 1 and "img/x.png" in problems[0]


def test_load_local_patterns_skips_comments_and_blanks(tmp_path):
    (tmp_path / ".public-check.local").write_text("# c\n\nFoo\n", encoding="utf-8")
    assert load_local_patterns(tmp_path) == ["foo"]


def test_load_local_patterns_without_file(tmp_path):
    assert load_local_patterns(tmp_path) == []


def test_this_project_is_clean():
    assert find_problems(PROJECT_ROOT, load_local_patterns(PROJECT_ROOT), history=False) == []


def test_unlisted_binary_types_outside_docs_are_flagged(tmp_path):
    files = {"videos/run.mp4": b"\x00\x00\x00 ftyp", "brief.pdf": b"%PDF-1.7\n\x00", "weights.pkl": b"\x80\x04K.",
             "model.h5": b"\x89HDF\r\n\x1a\n\x00", "data.parquet": b"PAR1\x00", "sheet.xlsx": b"PK\x03\x04\x00",
             "img/plate.svg": "<svg xmlns='http://www.w3.org/2000/svg'/>\n"}
    repo = make_repo(tmp_path, {"README.md": "# demo\n", **files})
    problems = find_problems(repo, [])
    for name in files:
        assert any(p.startswith(name) for p in problems), name


def test_utf16_text_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "notes.txt": "about SecretClient\n".encode("utf-16")})
    assert any(p.startswith("notes.txt") for p in find_problems(repo, ["secretclient"]))


def test_latin1_file_with_token_is_flagged(tmp_path):
    token = "ghp_" + "A1b2C3d4E5" * 3 + "F6g7H8"
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/a.py": f"# caf\xe9\nt = '{token}'\n".encode("latin-1")})
    assert any(p.startswith("src/a.py") for p in find_problems(repo, []))


def test_env_folder_and_suffix_are_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", ".env/config": "A=1\n", "app.env": "B=2\n"})
    problems = find_problems(repo, [])
    assert any(p.startswith(".env/config") for p in problems) and any(p.startswith("app.env") for p in problems)


def test_image_and_model_removed_from_history_are_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "img/plate.png": b"\x89PNG\x00", "ckpt/model.pt": b"\x00\x01"})
    git(repo, "rm", "-q", "img/plate.png", "ckpt/model.pt")
    git(repo, "commit", "-q", "-m", "second")
    problems = find_problems(repo, [])
    assert any("img/plate.png" in p and p.startswith("history") for p in problems)
    assert any("ckpt/model.pt" in p and p.startswith("history") for p in problems)


def test_word_in_file_name_is_flagged(tmp_path):
    write(tmp_path, {"README.md": "# demo\n", "notes/secretclient_notes.txt": "hello\n"})
    assert any("secretclient_notes.txt" in p for p in find_problems(tmp_path, ["secretclient"], history=False))


def test_non_ascii_file_name(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "# demo\n", "src/café.py": "x = 1\n"})
    assert find_problems(repo, []) == []


def test_main_says_what_was_not_checked(tmp_path, monkeypatch, capsys):
    write(tmp_path, {"README.md": "# demo\n"})
    monkeypatch.setattr("sys.argv", ["check-public", "--path", str(tmp_path)])
    main()
    err = capsys.readouterr().err
    assert ".public-check.local" in err and "history" in err


def test_docs_file_named_only_inside_another_name_is_flagged(tmp_path):
    repo = make_repo(tmp_path, {"README.md": "![demo](docs/data.gif)\n", "docs/a.gif": b"GIF89a",
                                "docs/data.gif": b"GIF89a"})
    problems = find_problems(repo, [])
    assert any(p.startswith("docs/a.gif") for p in problems)
    assert not any(p.startswith("docs/data.gif") for p in problems)


def test_helper_repos_ignore_global_git_config(tmp_path, monkeypatch):
    hostile = tmp_path / "global.gitconfig"
    hostile.write_text("[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = no-such-gpg-program\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(hostile))
    (tmp_path / "repo").mkdir()
    repo = make_repo(tmp_path / "repo", {"README.md": "# demo\n"})
    assert find_problems(repo, []) == []
