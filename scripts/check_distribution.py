"""Build sdist/wheel, install in a fresh venv and test outside the source checkout.

Run with ``python scripts/check_distribution.py`` after installing the dev extra.
Downloads runtime dependencies and pytest into a temporary virtual environment.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path


def run(*args: str, cwd: Path, env: dict[str, str]) -> None:
    """Run a checked subprocess with the isolated verification environment."""
    subprocess.run(args, cwd=cwd, env=env, check=True)


def main() -> None:
    """Verify the distribution including tests and the standalone SDK example."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory(prefix="celltwin-package-") as directory:
        work = Path(directory)
        env["MPLCONFIGDIR"] = str(work / "matplotlib")
        env["MPLBACKEND"] = "Agg"
        env["CELLTWIN_NASA_DIR"] = str(work / "no-external-data")
        env["CELLTWIN_LG_HG2_DIR"] = str(work / "no-external-data")
        env["CELLTWIN_STANFORD_DIR"] = str(work / "no-external-data")
        # Default build creates an sdist, then builds the wheel from that sdist.
        run(sys.executable, "-m", "build", "--outdir", str(work / "dist"), cwd=root, env=env)
        (wheel,) = (work / "dist").glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            assert "celltwin/py.typed" in archive.namelist(), "Wheel lacks typing marker"
        environment = work / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run(str(python), "-m", "pip", "install", str(wheel), "pytest", cwd=work, env=env)
        run(str(python), "-m", "pip", "check", cwd=work, env=env)
        run(
            str(python),
            "-c",
            "from pathlib import Path; import celltwin; "
            "p=Path(celltwin.__file__).resolve(); print('Testing installed package:', p); "
            "assert 'site-packages' in p.parts",
            cwd=work,
            env=env,
        )
        shutil.copytree(root / "tests", work / "tests")
        run(str(python), "-m", "pytest", "tests", "-q", cwd=work, env=env)
        shutil.copy2(root / "examples/sdk_quickstart.py", work / "sdk_quickstart.py")
        run(str(python), "sdk_quickstart.py", cwd=work, env=env)
        print(
            "Distribution verification passed: sdist -> wheel -> fresh install "
            "-> tests -> SDK workflow."
        )


if __name__ == "__main__":
    main()
