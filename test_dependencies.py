import sys
print(f'Python: {sys.version}')

try:
    import torch
    print(f'✓ torch {torch.__version__} (CUDA: {torch.cuda.is_available()})')
except: print('✗ torch')

try:
    import torchaudio
    print(f'✓ torchaudio {torchaudio.__version__}')
except: print('✗ torchaudio')

try:
    import numpy
    print(f'✓ numpy {numpy.__version__}')
except: print('✗ numpy')

try:
    import librosa
    print(f'✓ librosa {librosa.__version__}')
except: print('✗ librosa')

try:
    import sklearn
    print(f'✓ sklearn {sklearn.__version__}')
except: print('✗ sklearn')

try:
    from msclap import CLAP
    print('✓ msclap')
except Exception as e: print(f'✗ msclap: {e}')

try:
    from audiocraft.models import CompressionModel
    print('✓ audiocraft')
except Exception as e: print(f'✗ audiocraft: {e}')

try:
    import tkinter
    print('✓ tkinter')
except: print('✗ tkinter')
