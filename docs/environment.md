# Reproduction environments

`requirements.txt` gives flexible minimum versions for the public components.
`requirements-reproduction.txt` pins their direct dependencies as tested on
Linux x86-64 with CPython 3.12.3 and CPU-only PyTorch (no CUDA). Install into
an isolated environment and run the data-free tests. GitHub Actions uses the
Ubuntu 24.04 runner and a supported CPython 3.12 patch version; the job prints
its resolved interpreter version:

```bash
python -m pip install -r requirements-reproduction.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python examples/synthetic_check.py
```

These pins describe the CPU test environment. The study used a separate CUDA environment for training and inference.
