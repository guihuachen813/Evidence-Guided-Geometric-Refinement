# Reproduction environments

`requirements.txt` gives flexible minimum versions for the public components.
`requirements-reproduction.txt` pins their direct dependencies as tested on
Linux x86-64 with CPython 3.12.3 and CPU-only PyTorch. Install into an
isolated environment and run the data-free tests:

```bash
python -m pip install -r requirements-reproduction.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python examples/synthetic_check.py
```

The manuscript experiments were trained and evaluated on CUDA GPUs with the
same PyTorch and TorchVision APIs. GitHub Actions runs the test suite on the
Ubuntu 24.04 runner with CPython 3.12.
