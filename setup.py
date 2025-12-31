from setuptools import setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="sentenceml",
    version="1.0.0",
    description="Text data extraction using pattern learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Text Processing",
    ],
    package_dir={"sentenceml": "src"},
    packages=["sentenceml"],
    python_requires=">=3.8",
    extras_require={
        "dev": [
            "pytest>=7.0.0",
        ],
        "ner": [
            "spacy>=3.6.0",
        ],
    },
)
