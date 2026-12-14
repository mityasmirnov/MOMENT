"""Doc-test: run the README quick start exactly as written and compare with the '# ' expected-output lines.

Convention for the Usage quick start: in each fenced block, lines starting with '# ' are the expected output
of the code above them; everything else is run (bash lines as commands, python blocks as one script).
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _quick_start_blocks():
    text = (ROOT / "README.md").read_text()
    usage = text.split("## Usage", 1)[1].split("Real data", 1)[0]
    return re.findall(r"```(bash|python)\n(.*?)```", usage, flags=re.S)


def _split(body):
    code = [l for l in body.splitlines() if l.strip() and not l.startswith("#")]
    expected = [l[2:] for l in body.splitlines() if l.startswith("# ")]
    return code, expected


def _run(cmd, cwd, **kw):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, **kw)
    assert r.returncode == 0, r.stderr
    return [l.rstrip() for l in r.stdout.splitlines() if l.strip()]


def test_readme_quick_start(tmp_path):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    blocks = _quick_start_blocks()
    assert blocks, "no quick-start code blocks found under ## Usage"
    moment = Path(sys.executable).with_name("moment")
    for lang, body in blocks:
        code, expected = _split(body)
        if lang == "bash":
            out = []
            for line in code:
                argv = line.split()
                if argv[0] == "moment" and moment.exists():
                    argv[0] = str(moment)
                out += _run(argv, tmp_path)
        else:
            out = _run([sys.executable, "-c", "\n".join(code)], tmp_path)
        assert out == [e.rstrip() for e in expected], f"README {lang} block drifted:\n" + "\n".join(out)
