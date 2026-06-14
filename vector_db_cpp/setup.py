from setuptools import setup, Extension
import sys

# Attempt to import pybind11, or use a dummy if it is not installed yet
try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext
except ImportError:
    # This is a fallback if pybind11 is not installed yet
    from setuptools.command.build_ext import build_ext
    class Pybind11Extension(Extension):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

ext_modules = [
    Pybind11Extension(
        "vector_db",
        ["src/bindings.cpp", "src/vector_index.cpp"],
        cxx_std=14,
    ),
]

setup(
    name="vector_db",
    version="0.1.0",
    author="Antigravity",
    description="A custom C++ Vector DB extension using pybind11",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.7",
    setup_requires=["pybind11>=2.10.0"],
)
