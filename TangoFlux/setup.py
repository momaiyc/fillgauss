from setuptools import setup

setup(
    name="tangoflux",
    description="TangoFlux backbone used by FillGauss",
    version="0.1.0",
    packages=["tangoflux"],
    install_requires=[
        "torch==2.4.0",
        "torchaudio==2.4.0",
        "transformers==4.44.0",
        "diffusers==0.30.0",
        "accelerate==0.34.2",
        "datasets==2.21.0",
        "librosa",
        "tqdm",
    ],
)
