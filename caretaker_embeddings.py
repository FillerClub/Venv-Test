#!/usr/bin/env python3
"""
Caretaker Embeddings Module
Extracts embeddings from audio using CLAP and EnCodec for improved classification.

Models:
- CLAP (Microsoft): Semantic audio-text embeddings (512-dim)
- EnCodec (Meta): Neural codec tokens pooled to fixed embedding

Install requirements:
    pip install msclap audiocraft torch torchaudio numpy

Usage:
    from caretaker_embeddings import CaretakerEmbeddingExtractor
    
    extractor = CaretakerEmbeddingExtractor()
    embeddings = extractor.extract(audio_path)
"""

import os
import numpy as np
from typing import Dict, Optional, List
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Check for dependencies
HAS_TORCH = False
HAS_CLAP = False
HAS_ENCODEC = False

try:
    import torch
    import torchaudio
    HAS_TORCH = True
except ImportError:
    print("⚠️  torch/torchaudio not installed. Run: pip install torch torchaudio")

try:
    from msclap import CLAP
    HAS_CLAP = True
except ImportError:
    print("⚠️  msclap not installed. Run: pip install msclap")

try:
    from audiocraft.models import CompressionModel
    HAS_ENCODEC = True
except ImportError:
    try:
        from encodec import EncodecModel
        HAS_ENCODEC = "encodec"
    except ImportError:
        print("⚠️  audiocraft/encodec not installed. Run: pip install audiocraft")


class CLAPExtractor:
    """Extract CLAP embeddings from audio"""
    
    def __init__(self, version: str = '2023', use_cuda: bool = None):
        if not HAS_CLAP:
            raise ImportError("msclap not installed")
        
        if use_cuda is None:
            use_cuda = torch.cuda.is_available() if HAS_TORCH else False
        
        print("Loading CLAP model...")
        self.model = CLAP(version=version, use_cuda=use_cuda)
        self.use_cuda = use_cuda
        print(f"✓ CLAP loaded (cuda={use_cuda})")
    
    def extract(self, audio_path: str) -> np.ndarray:
        """Extract 512-dimensional CLAP embedding"""
        try:
            embedding = self.model.get_audio_embeddings([audio_path])
            return embedding[0]
        except Exception as e:
            print(f"CLAP extraction failed for {audio_path}: {e}")
            return np.zeros(512, dtype=np.float32)
    
    def extract_batch(self, audio_paths: List[str]) -> np.ndarray:
        """Extract embeddings for multiple files"""
        try:
            return self.model.get_audio_embeddings(audio_paths)
        except Exception as e:
            print(f"CLAP batch extraction failed: {e}")
            return np.zeros((len(audio_paths), 512), dtype=np.float32)
    
    def get_text_similarity(self, audio_embedding: np.ndarray, texts: List[str]) -> np.ndarray:
        """Get similarity scores between audio embedding and text descriptions"""
        text_embeddings = self.model.get_text_embeddings(texts)
        audio_norm = audio_embedding / (np.linalg.norm(audio_embedding) + 1e-8)
        text_norms = text_embeddings / (np.linalg.norm(text_embeddings, axis=1, keepdims=True) + 1e-8)
        return np.dot(text_norms, audio_norm)


class EnCodecExtractor:
    """Extract EnCodec embeddings from audio"""
    
    def __init__(self, use_cuda: bool = None):
        if not HAS_TORCH:
            raise ImportError("torch not installed")
        
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()
        
        self.device = "cuda" if use_cuda else "cpu"
        self.sample_rate = 24000
        
        print("Loading EnCodec model...")
        
        if HAS_ENCODEC == "encodec":
            from encodec import EncodecModel
            self.model = EncodecModel.encodec_model_24khz()
            self.model.set_target_bandwidth(6.0)
        elif HAS_ENCODEC:
            self.model = CompressionModel.get_pretrained('facebook/encodec_24khz')
        else:
            raise ImportError("No EnCodec available")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✓ EnCodec loaded (device={self.device})")
    
    def extract(self, audio_path: str) -> np.ndarray:
        """Extract EnCodec embedding by encoding and pooling"""
        try:
            waveform, sr = torchaudio.load(audio_path)
            
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            waveform = waveform.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                if hasattr(self.model, 'encode'):
                    encoded_frames = self.model.encode(waveform)
                    codes = encoded_frames[0][0]
                else:
                    encoded = self.model.encoder(waveform)
                    codes = self.model.quantizer.encode(encoded)
                
                codes_float = codes.float()
                mean_pool = codes_float.mean(dim=2).squeeze(0).cpu().numpy()
                std_pool = codes_float.std(dim=2).squeeze(0).cpu().numpy()
                
                embedding = np.concatenate([mean_pool.flatten(), std_pool.flatten()])
                return embedding.astype(np.float32)
                
        except Exception as e:
            print(f"EnCodec extraction failed for {audio_path}: {e}")
            return np.zeros(16, dtype=np.float32)


class CaretakerEmbeddingExtractor:
    """
    Combined embedding extractor for Caretaker-style audio analysis.
    
    Extracts:
    - CLAP: 512-dim semantic/emotional embeddings
    - EnCodec: Codec-based embeddings (captures degradation)
    - Semantic scores: Similarity to Caretaker-relevant text prompts
    """
    
    STAGE_PROMPTS = {
        "clear_music": "Clear vintage ballroom music with piano and strings",
        "nostalgic": "Nostalgic melancholic music with vinyl crackle",
        "distorted": "Heavily distorted music with artifacts and noise",
        "chaotic": "Chaotic broken music fragments with heavy processing",
        "ambient": "Dark ambient drone with no melody",
        "silence": "Quiet ambient noise with occasional crackle",
    }
    
    def __init__(self, use_clap: bool = True, use_encodec: bool = True, use_cuda: bool = None):
        self.clap_extractor = None
        self.encodec_extractor = None
        self.use_clap = use_clap and HAS_CLAP
        self.use_encodec = use_encodec and HAS_ENCODEC
        
        if use_cuda is None:
            use_cuda = torch.cuda.is_available() if HAS_TORCH else False
        
        if self.use_clap:
            try:
                self.clap_extractor = CLAPExtractor(use_cuda=use_cuda)
            except Exception as e:
                print(f"Failed to load CLAP: {e}")
                self.use_clap = False
        
        if self.use_encodec:
            try:
                self.encodec_extractor = EnCodecExtractor(use_cuda=use_cuda)
            except Exception as e:
                print(f"Failed to load EnCodec: {e}")
                self.use_encodec = False
        
        print(f"\n✓ CaretakerEmbeddingExtractor ready")
        print(f"  CLAP: {'enabled' if self.use_clap else 'disabled'}")
        print(f"  EnCodec: {'enabled' if self.use_encodec else 'disabled'}")
    
    def extract(self, audio_path: str) -> Dict[str, np.ndarray]:
        """Extract all embeddings from an audio file"""
        result = {
            'clap': None,
            'encodec': None,
            'semantic_scores': None,
            'combined': None,
        }
        
        combined_parts = []
        
        if self.use_clap and self.clap_extractor:
            clap_emb = self.clap_extractor.extract(audio_path)
            result['clap'] = clap_emb
            combined_parts.append(clap_emb)
            
            prompts = list(self.STAGE_PROMPTS.values())
            prompt_keys = list(self.STAGE_PROMPTS.keys())
            similarities = self.clap_extractor.get_text_similarity(clap_emb, prompts)
            result['semantic_scores'] = dict(zip(prompt_keys, similarities))
            combined_parts.append(similarities)
        
        if self.use_encodec and self.encodec_extractor:
            encodec_emb = self.encodec_extractor.extract(audio_path)
            result['encodec'] = encodec_emb
            combined_parts.append(encodec_emb)
        
        if combined_parts:
            result['combined'] = np.concatenate(combined_parts).astype(np.float32)
        
        return result
    
    def extract_batch(self, audio_paths: List[str], progress_callback=None) -> List[Dict]:
        """Extract embeddings for multiple files"""
        results = []
        total = len(audio_paths)
        
        for i, path in enumerate(audio_paths):
            if progress_callback:
                progress_callback(i + 1, total)
            results.append(self.extract(path))
        
        return results
    
    def get_embedding_dim(self) -> int:
        """Get dimension of combined embedding"""
        dim = 0
        if self.use_clap:
            dim += 512 + len(self.STAGE_PROMPTS)
        if self.use_encodec:
            dim += 16
        return dim
    
    @staticmethod
    def embedding_to_features(embedding: np.ndarray, prefix: str = "emb") -> Dict[str, float]:
        """Convert embedding array to feature dict for storage"""
        return {f"{prefix}_{i}": float(v) for i, v in enumerate(embedding)}
    
    @staticmethod
    def features_to_embedding(features: Dict[str, float], prefix: str = "emb") -> Optional[np.ndarray]:
        """Convert feature dict back to embedding array"""
        keys = sorted([k for k in features.keys() if k.startswith(f"{prefix}_")],
                     key=lambda x: int(x.split("_")[-1]))
        if not keys:
            return None
        return np.array([features[k] for k in keys], dtype=np.float32)


def check_dependencies() -> Dict[str, bool]:
    """Check available dependencies"""
    return {
        'torch': HAS_TORCH,
        'clap': HAS_CLAP,
        'encodec': bool(HAS_ENCODEC),
        'cuda': torch.cuda.is_available() if HAS_TORCH else False,
    }


def main():
    """Test the embedding extractor"""
    import sys
    
    print("=" * 60)
    print("Caretaker Embedding Extractor")
    print("=" * 60)
    
    deps = check_dependencies()
    print("\nDependencies:")
    for name, available in deps.items():
        print(f"  {'✓' if available else '✗'} {name}")
    
    if not deps['clap'] and not deps['encodec']:
        print("\n⚠️  No embedding models available!")
        print("Install: pip install msclap audiocraft torch torchaudio")
        return
    
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
        if os.path.exists(audio_path):
            print(f"\nExtracting from: {audio_path}")
            
            extractor = CaretakerEmbeddingExtractor()
            result = extractor.extract(audio_path)
            
            print(f"\nResults:")
            if result['clap'] is not None:
                print(f"  CLAP: shape={result['clap'].shape}")
            if result['encodec'] is not None:
                print(f"  EnCodec: shape={result['encodec'].shape}")
            if result['semantic_scores']:
                print(f"  Semantic scores:")
                for name, score in sorted(result['semantic_scores'].items(), 
                                         key=lambda x: x[1], reverse=True):
                    bar = "█" * int((score + 0.5) * 20)
                    print(f"    {name:15s}: {score:+.3f} {bar}")
            if result['combined'] is not None:
                print(f"  Combined: shape={result['combined'].shape}")
        else:
            print(f"File not found: {audio_path}")
    else:
        print("\nUsage: python caretaker_embeddings.py <audio_file>")


if __name__ == "__main__":
    main()
