# Venv Setup Guide (Micromamba on CachyOS / Arch Linux)

Step-by-step instructions to set up a virtual environment and run
`caretaker_dataset.py` on a fresh CachyOS (or Arch-based) machine.

---

## 1. Install System Prerequisites

```bash
# Install micromamba via pacman (CachyOS/Arch)
sudo pacman -S micromamba

# tk is needed for tkinter (the GUI toolkit used by caretaker_dataset.py)
sudo pacman -S tk
```

If `micromamba` is not in the CachyOS/Arch repos, install it manually:

```bash
# Download the latest micromamba binary
curl -L https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C ~/.local/bin/ --strip-components=1 bin/micromamba

# Add to your shell (bash example; adjust for zsh/fish)
echo 'export MAMBA_ROOT_PREFIX=~/micromamba' >> ~/.bashrc
echo 'eval "$(micromamba shell hook --shell bash)"' >> ~/.bashrc
source ~/.bashrc
```

---

## 2. Create the Micromamba Environment

Use Python 3.11 for the best compatibility across PyTorch, audiocraft, and msclap.

```bash
micromamba create -n caretaker python=3.11 -c conda-forge -y
micromamba activate caretaker
```

Verify Python is running from the environment:

```bash
python --version
# Should print: Python 3.11.x
```

---

## 3. Install PyTorch

PyTorch and torchaudio are best installed through conda channels for proper
CUDA integration. Choose the command that matches your hardware.

### With NVIDIA GPU (CUDA 12.x)

```bash
micromamba install pytorch torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y
```

### With NVIDIA GPU (CUDA 11.8)

```bash
micromamba install pytorch torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

### CPU Only (no NVIDIA GPU)

```bash
micromamba install pytorch torchaudio cpuonly -c pytorch -y
```

Verify the install:

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## 4. Install Core Python Dependencies

These are the direct dependencies of `caretaker_dataset.py`:

```bash
pip install numpy librosa scikit-learn
```

---

## 5. Install Embedding Dependencies (Optional but Recommended)

The embedding models (CLAP and EnCodec) give `caretaker_dataset.py` access to
its full feature set. Without them the program still runs, but embedding-based
features will be disabled.

### msclap (Microsoft CLAP)

```bash
pip install msclap
```

### audiocraft (Meta EnCodec)

```bash
pip install audiocraft
```

> **Note:** If `audiocraft` fails to install, you can try the standalone EnCodec
> package as a fallback:
>
> ```bash
> pip install encodec
> ```

---

## 6. Install Companion App Dependencies (Optional)

These are only needed if you also want to run `companion_app.py`. They are
**not** required for `caretaker_dataset.py`.

```bash
pip install -r requirements.txt
```

---

## 7. Verify Everything Works

Run the dependency checker included in the repo:

```bash
python test_dependencies.py
```

Expected output when all dependencies are installed (GPU example):

```
Python: 3.11.x (main, ...) [GCC ...]
✓ torch 2.x.x (CUDA: True)
✓ torchaudio 2.x.x
✓ numpy 1.x.x
✓ librosa 0.10.x
✓ sklearn 1.x.x
✓ msclap
✓ audiocraft
✓ tkinter
```

Every line should show a checkmark. If any show `✗`, revisit the
corresponding install step above.

---

## 8. Run the Program

```bash
python caretaker_dataset.py
```

This opens a GUI window (tkinter). Make sure you are running in a graphical
desktop session, not a headless TTY.

> **Wayland note:** If the GUI doesn't appear or looks broken under Wayland,
> try launching with the X11 backend:
>
> ```bash
> GDK_BACKEND=x11 python caretaker_dataset.py
> ```

---

## Quick Reference (Copy-Paste Block)

For convenience, here is the entire setup condensed into one block. This
assumes CachyOS with an NVIDIA GPU and CUDA 12.x:

```bash
# System packages
sudo pacman -S micromamba tk

# Create and activate environment
micromamba create -n caretaker python=3.11 -c conda-forge -y
micromamba activate caretaker

# PyTorch (swap pytorch-cuda version to match your driver)
micromamba install pytorch torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y

# Python packages
pip install numpy librosa scikit-learn msclap audiocraft

# Verify
python test_dependencies.py

# Run
python caretaker_dataset.py
```

---

## Reactivating the Environment Later

Every time you open a new terminal and want to use this project:

```bash
micromamba activate caretaker
cd /path/to/Venv-Test
python caretaker_dataset.py
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'tkinter'`

tkinter is provided by the system `tk` package on Arch. Make sure it is
installed:

```bash
sudo pacman -S tk
```

If it still fails, install tk inside the micromamba environment:

```bash
micromamba install tk -c conda-forge -y
```

### PyTorch cannot find CUDA

1. Confirm your NVIDIA driver is installed: `nvidia-smi`
2. Make sure the `pytorch-cuda` version you installed matches the CUDA version
   shown by `nvidia-smi`.
3. Reinstall PyTorch with the correct CUDA version (see Step 3).

### audiocraft install fails

audiocraft has a heavy dependency tree. If pip cannot resolve it:

```bash
pip install audiocraft --no-deps
pip install xformers encodec lameenc flashy
```

Or fall back to the standalone encodec package:

```bash
pip install encodec
```

### msclap import errors

msclap may pull in a conflicting version of transformers. Pin it if needed:

```bash
pip install msclap transformers==4.40.0
```
