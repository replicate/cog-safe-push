from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="cog-safe-push",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "replicate>=1.0.3,<2",
        "anthropic>=0.125.0,<1",
        "pillow>=10.0.0",
        "ruff>=0.6.1,<1",
        "pydantic>=2,<3",
        "PyYAML>=6,<7",
        "requests>=2,<3",
        "jq>=1.6.0,<2",
    ],
    entry_points={
        "console_scripts": [
            "cog-safe-push=cog_safe_push.main:main",
        ],
    },
    author="Andreas Jansson",
    author_email="andreas@replicate.com",
    description="Safely push a Cog model, with tests",
    long_description=Path("README.md").read_text(),
    long_description_content_type="text/markdown",
    url="https://github.com/andreasjansson/cog-safe-push",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.11",
)
