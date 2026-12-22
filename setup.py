#!/usr/bin/env python

from pathlib import Path

from setuptools import find_packages, setup

import project

ROOT = Path(__file__).parent


def load_requirements(name="requirements.txt"):
    lines = (line.split("#")[0].strip() for line in (ROOT / name).read_text().splitlines())
    return [line for line in lines if line]


setup(
    name="project",  # TODO: edit your project name
    version=project.__version__,
    description=project.__docs__,
    author=project.__author__,
    author_email=project.__author_email__,
    url=project.__homepage__,
    license=project.__license__,
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["project", "project.*"]),
    python_requires=">=3.10",
    install_requires=load_requirements(),
)
