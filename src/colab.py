"""Make the notebooks work the same way in Google Colab, in VS Code and in local Jupyter.

In Colab:
    setup()  -> clones the repo into /content/ANN-Advanced-Classification (or pulls it), cd's into it,
                adds it to sys.path and installs packages Colab lacks (lime, optuna, ...).
    push(branch, message, paths) -> commits ONLY the given paths and pushes them to `branch`,
                using a GitHub token stored in Colab Secrets under the name GITHUB_TOKEN.
Elsewhere:
    setup()  -> only finds the repository root, cd's into it and adds it to sys.path.
    push()   -> does nothing (use git in your terminal instead).

The token is never printed, never written to a file and never stored in .git/config.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .config import GITHUB_OWNER, REPO_NAME, REPO_URL

COLAB_DIR = Path("/content") / REPO_NAME
# Packages that Google Colab does not pre-install (pip name, import name).
COLAB_EXTRA_PACKAGES = [("lime", "lime"), ("optuna", "optuna"), ("shap", "shap"), ("xgboost", "xgboost")]


def in_colab():
    """True when running inside Google Colab."""
    return "google.colab" in sys.modules   # the Colab kernel always imports it at start-up


def _repo_root():
    """The repository root: the folder that contains src/ (this file lives in src/)."""
    return Path(__file__).resolve().parent.parent


def _run(cmd, cwd=None, secret=None):
    """Run a command; if it fails, show its output with the secret (token) masked."""
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        out = (r.stdout + r.stderr)
        if secret:
            out = out.replace(secret, "***")
        safe_cmd = " ".join(cmd).replace(secret, "***") if secret else " ".join(cmd)
        raise RuntimeError(f"Command failed: {safe_cmd}\n{out}")
    return r.stdout.strip()


def setup(pull=True, install=True):
    """Prepare the environment and return the repository root (a Path)."""
    if in_colab():
        if not (COLAB_DIR / ".git").exists():
            if "<owner>" in REPO_URL:
                raise RuntimeError("Set GITHUB_OWNER in src/config.py (and REPO_URL in the first notebook cell).")
            _run(["git", "clone", "-q", REPO_URL, str(COLAB_DIR)])
        elif pull:
            try:   # keep the shared code (src/, data/) up to date; local notebook edits are not touched
                print(_run(["git", "pull", "--ff-only", "-q"], cwd=COLAB_DIR) or "Repository up to date.")
            except RuntimeError as e:
                print("git pull skipped:", str(e).splitlines()[0])
        root = COLAB_DIR
        if install:
            missing = [pip for pip, mod in COLAB_EXTRA_PACKAGES if importlib.util.find_spec(mod) is None]
            if missing:
                print("Installing:", ", ".join(missing))
                _run([sys.executable, "-m", "pip", "install", "-q", *missing])
    else:
        root = _repo_root()

    os.chdir(root)                       # relative paths (data/, results/, figures/) now work everywhere
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    print(f"Repository root: {root}  |  Colab: {in_colab()}")
    return root


def push(branch, message, paths, name=None, email=None):
    """Commit ONLY `paths` and push them to `branch` (Colab only).

    Example (notebook 02, at the very end):
        push("feature/02-svm-sami", "SVM: tuning and test results",
             ["results/svm_tuned_summary.csv", "results/svm_tuned_folds.csv", "figures/02_svm"])

    Prerequisite: Colab sidebar -> key icon (Secrets) -> add GITHUB_TOKEN (a fine-grained token with
    'Contents: read and write' on this repo) and enable notebook access. Optionally add GIT_NAME and
    GIT_EMAIL secrets for the commit author.
    Note: the .ipynb you edit in Colab is NOT inside the cloned repo. Save the notebook itself with
    Colab's "File -> Save a copy in GitHub" to the same branch.
    """
    if not in_colab():
        print("push() only works in Colab. Locally, use git in a terminal (see README).")
        return
    from google.colab import userdata   # only available in Colab

    token = userdata.get("GITHUB_TOKEN")
    name = name or _secret_or_none(userdata, "GIT_NAME") or "Colab user"
    email = email or _secret_or_none(userdata, "GIT_EMAIL") or "colab@users.noreply.github.com"
    if isinstance(paths, (str, Path)):
        paths = [paths]
    cwd = COLAB_DIR

    _run(["git", "config", "user.name", name], cwd=cwd)
    _run(["git", "config", "user.email", email], cwd=cwd)
    # Switch to the branch (create it from the current commit if it does not exist yet).
    branches = _run(["git", "branch", "--list", branch], cwd=cwd)
    _run(["git", "checkout", "-q", branch] if branches else ["git", "checkout", "-q", "-b", branch], cwd=cwd)
    _run(["git", "add", "--", *map(str, paths)], cwd=cwd)
    if not _run(["git", "diff", "--cached", "--name-only"], cwd=cwd):
        print("Nothing to commit for the given paths.")
        return
    _run(["git", "commit", "-q", "-m", message], cwd=cwd)
    # Push to an explicit URL: the token is used for this command only and is never saved to disk.
    url = f"https://x-access-token:{token}@github.com/{GITHUB_OWNER}/{REPO_NAME}.git"
    _run(["git", "push", "-q", url, f"HEAD:refs/heads/{branch}"], cwd=cwd, secret=token)
    print(f"Pushed to branch '{branch}'. Open a Pull Request on GitHub to merge it into main.")


def _secret_or_none(userdata, key):
    try:
        return userdata.get(key)
    except Exception:   # secret not defined or access not granted
        return None
