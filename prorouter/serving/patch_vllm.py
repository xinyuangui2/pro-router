"""Apply the in-engine verifier patch to an installed vLLM.

Stock vLLM works with the pipeline: the driver computes the verifier features
from the top-20 log-probabilities. The patch moves that work into vLLM's
sampler, so the features and the ship-or-escalate decision are produced during
decoding. The patch is 11 Python files and needs no recompilation.

    prorouter patch-vllm            # apply to the installed vllm==0.19.1
    prorouter patch-vllm --check    # report the state, change nothing
    prorouter patch-vllm --revert   # restore stock vLLM
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path
from typing import Optional

BASE_VERSION = "0.19.1"
PATCH = Path(__file__).parent / "vllm_patch" / "in_engine_head.patch"


def _site_dir(vllm_dir: Optional[str]) -> Path:
    """The directory that contains the `vllm/` package."""
    if vllm_dir:
        root = Path(vllm_dir).resolve()
        return root if (root / "vllm").is_dir() else root.parent
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("vLLM is not installed. Run: pip install vllm==" + BASE_VERSION)
    try:
        from importlib.metadata import version
        found = version("vllm")
    except Exception:
        found = None
    if found is not None and found != BASE_VERSION:
        raise SystemExit(f"the patch is for vllm=={BASE_VERSION}; found vllm=={found}")
    return Path(list(spec.submodule_search_locations)[0]).resolve().parent


def _git_apply(site: Path, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "apply", *flags, str(PATCH)], cwd=site,
                          capture_output=True, text=True)


def state(vllm_dir: Optional[str] = None) -> str:
    """`patched`, `stock`, or `unknown` (the files match neither)."""
    site = _site_dir(vllm_dir)
    if _git_apply(site, "--reverse", "--check").returncode == 0:
        return "patched"
    if _git_apply(site, "--check").returncode == 0:
        return "stock"
    return "unknown"


def main(check: bool = False, revert: bool = False,
         vllm_dir: Optional[str] = None) -> int:
    if shutil.which("git") is None:
        raise SystemExit("patch-vllm needs the `git` command")
    site = _site_dir(vllm_dir)
    now = state(vllm_dir)
    print(f"vLLM at {site / 'vllm'}: {now}")
    if check:
        return 0
    if now == "unknown":
        raise SystemExit(
            f"the vLLM files match neither stock {BASE_VERSION} nor the patched "
            f"version. Reinstall with: pip install --force-reinstall --no-deps "
            f"vllm=={BASE_VERSION}")
    want = "stock" if revert else "patched"
    if now == want:
        print("nothing to do")
        return 0
    res = _git_apply(site, "--reverse") if revert else _git_apply(site)
    if res.returncode != 0:
        raise SystemExit(res.stderr.strip() or "git apply failed")
    print(f"vLLM is now {want}. Restart any running engines.")
    return 0
