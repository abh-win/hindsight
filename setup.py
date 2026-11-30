from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext = Pybind11Extension(
    "hindsight._core",
    ["src/hindsight/_core.cpp"],
    cxx_std=17,
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)
setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
