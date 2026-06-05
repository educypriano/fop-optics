"""Setup file for FOP-OPTICS package."""
import os
from setuptools import setup, find_packages

HERE = os.path.abspath(os.path.dirname(__file__))


def read_readme():
    """Read README.md safely."""
    path = os.path.join(HERE, "README.md")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return "FOP-OPTICS clustering algorithm"


setup(
    name="fop-optics",
    version="1.0.0",
    description="FOP-OPTICS: Improved OPTICS clustering for uneven density datasets",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    author="Tang et al. (2021) \u2013 Python implementation",
    author_email="",
    url="https://github.com/your-org/fop-optics",
    packages=find_packages(exclude=["tests", "tests.*"]),
    include_package_data=True,
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "scikit-learn>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    keywords="clustering OPTICS density-based uneven-density noise-detection",
)

