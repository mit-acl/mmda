from setuptools import setup, find_packages

setup(
    name='mmda',
    version='0.1.0',    
    url='url',
    license='MIT',
    packages=find_packages(include=["mmda*"]),
    install_requires=[
        'numpy<2.0',
        'scipy',
        'matplotlib',
        'pyyaml',
        'open3d',
        'torch',
        'scikit-learn',
        'clipperpy',
        'ipympl',
        'robotdatapy',
    ],
)
