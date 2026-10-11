"""Package already-built native kernels; wheel creation never compiles kernels."""

from pathlib import Path
from setuptools import Distribution, setup
from wheel.bdist_wheel import bdist_wheel


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return (
            Path(__file__).parent / "src/vertex_lab/aot/artifacts/manifest.json"
        ).is_file()


class NativeWheel(bdist_wheel):
    def get_tag(self):
        python, abi, platform = super().get_tag()
        if not self.root_is_pure:
            return "py3", "none", platform
        return python, abi, platform


setup(distclass=NativeDistribution, cmdclass={"bdist_wheel": NativeWheel})
