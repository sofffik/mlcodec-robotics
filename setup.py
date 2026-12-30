"""Builds the C libraries of the package; everything else is in pyproject.toml. They are loaded through ctypes, not imported."""

import os
import re
import shutil
import subprocess
import sys
import tempfile

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

EXACT = "-ffp-contract=off"  # required: predictions must be the same to the last bit on every machine
DCX = "csrc/dcx"
MLC = "csrc/mlcodec"
THREADS = [] if sys.platform == "win32" else ["-pthread"]
HIDDEN = "-fvisibility=hidden"
FLAGS = {
    "mlcodec_robotics._rbt": ["-O3", EXACT],
    "mlcodec_robotics._dcx._libdcx": [
        "-O2",
        EXACT,
        HIDDEN,
        *THREADS,
    ],
    # as mlcodec builds them itself
    "mlcodec_robotics._mlcodec._lib.fdl4": ["-O3", EXACT, HIDDEN, *THREADS],
    "mlcodec_robotics._mlcodec._lib.fdli": ["-O3", HIDDEN, *THREADS],
    "mlcodec_robotics._mlcodec._lib.fdlr": ["-O2", EXACT, "-fno-fast-math", HIDDEN, *THREADS],
}


HERE = os.path.dirname(os.path.abspath(__file__))


def pypi_readme():
    """README.md for the PyPI page. PyPI does not resolve relative links, so point them at the files of this version."""
    with open(os.path.join(HERE, "mlcodec_robotics", "__init__.py"), encoding="utf-8") as f:
        version = re.search(r'^__version__ = [\'"]([^\'"]+)', f.read(), re.M).group(1)
    with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
        text = f.read()
    text = re.sub(
        r" @ git\+https://github\.com/sofffik/mlcodec-robotics", "", text
    )  # on PyPI the package is installed by name
    text = re.sub(r'"?git\+https://github\.com/sofffik/mlcodec-robotics"?', "mlcodec-robotics", text)
    page = "https://github.com/sofffik/mlcodec-robotics/blob/v%s/" % version
    raw = "https://raw.githubusercontent.com/sofffik/mlcodec-robotics/v%s/" % version
    text = re.sub(r'(src=|srcset=)"(?!https?:)', lambda m: m.group(1) + '"' + raw, text)
    text = re.sub(r"(!\[[^\]]*\]\()(?!https?:|#)", lambda m: m.group(1) + raw, text)
    return re.sub(r'(\]\(|href=")(?!https?:|mailto:|#)', lambda m: m.group(1) + page, text)


class BuildExt(build_ext):
    """gcc or clang where there is one; else, and always on Windows, the clang of the package ziglang"""

    def get_ext_filename(self, name):
        """mlcodec looks for its libraries under fixed names"""
        *folder, base = name.split(".")  # setuptools asks with and without the folder
        if base not in ("fdl4", "fdli", "fdlr"):
            return super().get_ext_filename(name)
        plain = {"win32": f"{base}.dll", "darwin": f"lib{base}.dylib"}.get(sys.platform, f"lib{base}.so")
        return os.path.join(*folder, plain)

    def build_extension(self, ext):
        flags = FLAGS[ext.name]
        compiler = getattr(self.compiler, "compiler", None)
        if self.compiler.compiler_type != "msvc" and compiler and shutil.which(compiler[0]):
            ext.extra_compile_args = flags
            return super().build_extension(ext)
        out = os.path.abspath(self.get_ext_fullpath(ext.name))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with tempfile.TemporaryDirectory() as d:  # zig leaves .pdb and .lib next to its output
            made = os.path.join(d, os.path.basename(out))
            shared = ["-shared"] if sys.platform == "win32" else ["-shared", "-fPIC"]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ziglang",
                    "cc",
                    "-mcpu=baseline",  # not the processor of the building machine
                    *flags,
                    *shared,
                    "-o",
                    made,
                    *ext.sources,
                    *([] if sys.platform == "win32" else ["-lm"]),
                ],
                check=True,
            )
            shutil.copyfile(made, out)


setup(
    long_description=pypi_readme(),
    long_description_content_type="text/markdown",
    ext_modules=[
        Extension(
            "mlcodec_robotics._rbt", ["csrc/rbt.c"], depends=["csrc/rbt_many.h"], define_macros=[("RBT_PYMODULE", "1")]
        ),
        Extension(
            "mlcodec_robotics._dcx._libdcx",
            [f"{DCX}/lib/dcx.c"],
            depends=[f"{DCX}/dcx/{n}" for n in sorted(os.listdir(f"{DCX}/dcx"))],
            extra_link_args=THREADS,
        ),
        *(
            Extension(
                f"mlcodec_robotics._mlcodec._lib.{n}",
                [f"{MLC}/{n}.c"],
                depends=[f"{MLC}/fdl4_tpl.h"] if n == "fdl4" else [],
                extra_link_args=THREADS,
            )
            for n in ("fdl4", "fdli", "fdlr")
        ),
    ],
    cmdclass={"build_ext": BuildExt},
)
