"""Load every native library of an installed package without importing the package (its dependencies are not installed).
Usage, from outside the checkout: python load_libraries.py MODULE"""

import ctypes
import importlib.util
import pathlib
import sys

root = pathlib.Path(importlib.util.find_spec(sys.argv[1]).origin).parent
libraries = sorted(p for p in root.rglob("*") if p.suffix in (".so", ".pyd", ".dll", ".dylib"))
assert libraries, "no native library in " + str(root)
for path in libraries:
    ctypes.CDLL(str(path))
    print("loads:", path.relative_to(root))
