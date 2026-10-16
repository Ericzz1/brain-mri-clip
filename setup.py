from pathlib import Path
from setuptools import find_packages, setup

requirements = [
    line for line in (Path(__file__).parent / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]
setup(
    name="brain-mri-clip",
    version="0.2.0",
    description="Joint vision-language-diagnosis representation learning for brain MRI",
    python_requires=">=3.10,<3.11",
    packages=find_packages(),
    py_modules=["train", "train_downstream", "summarize_kfold"],
    install_requires=requirements,
)
