"""Build a Python 3 wheel containing a native library with no CPython ABI dependency."""
from pathlib import Path
import re
from shutil import copy2
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
VERSION = re.search(r'^version = "([^"]+)"', MANIFEST, re.MULTILINE)[1]


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class NativeBuild(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib).resolve().parent / "cargo"
        subprocess.run(
            [
                "cargo", "rustc", "--lib", "--release", "--no-default-features",
                "--features", "ffi,parallel", "--crate-type", "cdylib", "--target-dir", str(target),
            ],
            cwd=ROOT,
            check=True,
        )
        filename = {"win32": "puremp.dll", "darwin": "libpuremp.dylib"}.get(
            sys.platform, "libpuremp.so"
        )
        copy2(target / "release" / filename, Path(self.build_lib) / "puremp" / filename)


class NativeWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


setup(
    version=VERSION,
    distclass=NativeDistribution,
    cmdclass={"build_py": NativeBuild, "bdist_wheel": NativeWheel},
)
