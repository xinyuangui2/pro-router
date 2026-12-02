"""The runtime vLLM patch: diff application, the import hook, child processes."""
import difflib
import os
import subprocess
import sys
import textwrap

import pytest

from prorouter.serving import inengine

OLD = "A = 1\n\n\ndef f():\n    return 'stock'\n\n\nB = 2\n"
NEW = "A = 1\nEXTRA = True\n\n\ndef f():\n    return 'patched'\n\n\nB = 2\n"
ADDED = "VALUE = 42\n"


def _fake_vllm(tmp_path):
    """A tiny package `fakevllm` and a patch that edits one module and adds one."""
    pkg = tmp_path / "site" / "fakevllm"
    (pkg / "v1").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "v1" / "__init__.py").write_text("")
    (pkg / "v1" / "mod.py").write_text(OLD)
    diff = "".join(difflib.unified_diff(
        OLD.splitlines(True), NEW.splitlines(True),
        "a/fakevllm/v1/mod.py", "b/fakevllm/v1/mod.py"))
    diff += ("diff --git a/fakevllm/v1/new.py b/fakevllm/v1/new.py\nnew file mode 100644\n"
             "--- /dev/null\n+++ b/fakevllm/v1/new.py\n@@ -0,0 +1 @@\n+" + ADDED)
    patch = tmp_path / "fake.patch"
    patch.write_text(diff)
    return tmp_path / "site", patch


def test_apply_hunks_matches_and_rejects(tmp_path):
    site, patch = _fake_vllm(tmp_path)
    mods = inengine.build(site, patch)
    assert mods["fakevllm.v1.mod"][1] == NEW
    assert mods["fakevllm.v1.new"][1] == ADDED
    (site / "fakevllm" / "v1" / "mod.py").write_text(OLD.replace("stock", "other"))
    with pytest.raises(inengine.PatchError):
        inengine.build(site, patch)


def test_real_patch_parses():
    files = inengine.parse_patch(inengine.PATCH.read_text())
    assert len(files) == 11 and "vllm/v1/cascade_lp_classifier.py" in files
    assert all(hunks for hunks in files.values())


_CHILD = textwrap.dedent("""
    import sys
    from pathlib import Path
    from prorouter.serving import inengine
    patch = Path(sys.argv[1])
    if sys.argv[2] == "late":
        import fakevllm.v1.mod
    try:
        inengine.enable(package="fakevllm", patch=patch, check_version=False,
                        propagate=False)
    except inengine.PatchError as e:
        print("ERR", e); raise SystemExit(0)
    import fakevllm.v1.mod as m, fakevllm.v1.new as n
    print(m.f(), m.EXTRA, n.VALUE, Path(m.__file__).read_text() == sys.argv[3])
""")


def _run(code, *args, env=None):
    return subprocess.run([sys.executable, "-c", code, *args], env=env,
                          capture_output=True, text=True, check=True).stdout.strip()


def test_hook_patches_imports_without_touching_disk(tmp_path):
    site, patch = _fake_vllm(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(site))
    # A stale .pyc of the stock module must not win over the hook.
    _run("import fakevllm.v1.mod", env=env)
    assert _run(_CHILD, str(patch), "early", OLD, env=env) == "patched True 42 True"
    assert _run("import fakevllm.v1.mod as m; print(m.f())", env=env) == "stock"
    assert _run(_CHILD, str(patch), "late", OLD, env=env).startswith("ERR enable() must run before")


def test_sitecustomize_enables_child_processes(tmp_path):
    env = dict(os.environ)
    env.pop(inengine.ENV, None)
    env.pop("PYTHONPATH", None)
    out = _run(textwrap.dedent("""
        import os, subprocess, sys
        from prorouter.serving import inengine
        inengine._propagate()
        r = subprocess.run([sys.executable, "-c",
            "import sys, sitecustomize; print(sitecustomize.__file__)"],
            capture_output=True, text=True)
        print(os.environ[inengine.ENV], r.stdout.strip(), "|", r.stderr.strip()[:60])
    """), env=env)
    assert out.startswith("1 ") and "_autoload" in out
    # vLLM is not installed in the test environment, so the hook reports why it is off.
    assert "in-engine verifier hook is off" in out or out.endswith("|")
