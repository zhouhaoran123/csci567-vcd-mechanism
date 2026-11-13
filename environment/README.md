# Historical environment reference

These records come from the previously completed 60-question RTX 4090 feasibility case. They pin a known historical environment; they do **not** certify that a new environment is installed or validated.

- OS: Linux; Python 3.9.25; CUDA runtime 11.8.
- torch 2.0.1+cu118; torchvision 0.15.2+cu118.
- transformers 4.31.0; tokenizers 0.13.3; accelerate 0.21.0; peft 0.4.0.
- bitsandbytes 0.41.0 was installed historically, but inference used FP16 without quantization.

`requirements.linux-cu118.lock.txt` is copied unchanged from the historical portable lock. It includes Linux/CUDA-specific dependencies and is intended for later isolated server setup, not installation into the Windows development environment.

`constraints.txt` preserves the earlier compatibility constraints. `reference_manifests/` contains the source and model reference manifests, not model files. `provenance.json` identifies the copied records and their SHA-256 hashes.

The original `pip_freeze.txt` is not used as an installation input because it contains old machine-local wheel paths. Do not reuse the old absolute server path for the vision encoder; resolve the pinned checkpoint in the new server setup and record any configuration redirection.

No package installation, model download, server connection, or CUDA test has been performed for this new repository in Stage 1.
