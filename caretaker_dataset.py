#!/usr/bin/env python3
"""
Caretaker Dataset Builder v3
A GUI tool for curating and labeling audio files for Caretaker-style analysis.

NEW IN V3:
- 4-class grouping mode (1-2, 3, 4-5, 6)
- CLAP + EnCodec embedding support
- Duration-weighted training
- Combined librosa + embedding features

Features:
- Sort by track number, filename, duration, stage
- Play with external player (VLC, mpv, system default)
- Import/Export CSV
- View individual track features and embeddings
- Batch feature extraction
- Train classifier with modern embeddings
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import json
import os
import re
import subprocess
import platform
import threading
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict, Any
import math

# Analysis
try:
    import numpy as np
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    print("Warning: librosa not installed. Audio analysis disabled.")
    print("Install with: pip install numpy librosa")

# ML
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    import pickle
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Note: sklearn not installed. Training disabled.")
    print("Install with: pip install scikit-learn")

# Embeddings (optional)
HAS_EMBEDDINGS = False
try:
    from caretaker_embeddings import CaretakerEmbeddingExtractor, check_dependencies
    emb_deps = check_dependencies()
    HAS_EMBEDDINGS = emb_deps.get('clap', False) or emb_deps.get('encodec', False)
    if HAS_EMBEDDINGS:
        print("✓ Embedding models available")
except ImportError:
    print("Note: caretaker_embeddings not available. Using librosa features only.")


# Stage grouping for 4-class mode
STAGE_GROUPS = {
    1: "A",  # Group A: Stages 1-2 (Clear music)
    2: "A",
    3: "B",  # Group B: Stage 3 (Transitional - unique)
    4: "C",  # Group C: Stages 4-5 (Chaotic)
    5: "C",
    6: "D",  # Group D: Stage 6 (Ambient)
}

GROUP_NAMES = {
    "A": "Stages 1-2 (Clear)",
    "B": "Stage 3 (Transitional)",
    "C": "Stages 4-5 (Chaotic)",
    "D": "Stage 6 (Ambient)",
}

GROUP_TO_INT = {"A": 0, "B": 1, "C": 2, "D": 3}
INT_TO_GROUP = {0: "A", 1: "B", 2: "C", 3: "D"}


@dataclass
class DatasetEntry:
    """A single labeled audio file"""
    filepath: str
    filename: str
    stage: int  # 1-6, 0 = unlabeled
    notes: str = ""
    added_date: str = ""
    duration_seconds: float = 0.0
    track_number: int = 0
    features: Dict[str, float] = field(default_factory=dict)
    embeddings: Dict[str, float] = field(default_factory=dict)  # NEW: embedding features
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'DatasetEntry':
        d.setdefault('track_number', 0)
        d.setdefault('notes', '')
        d.setdefault('features', {})
        d.setdefault('embeddings', {})
        return cls(**d)
    
    def get_group(self) -> Optional[str]:
        """Get 4-class group (A, B, C, D) or None if unlabeled"""
        if self.stage == 0:
            return None
        return STAGE_GROUPS.get(self.stage)
    
    def has_embeddings(self) -> bool:
        """Check if embeddings have been extracted"""
        return bool(self.embeddings)


def extract_track_number(filename: str) -> int:
    """Extract track number from filename"""
    patterns = [
        r'-\s*(\d+)\s+[A-Za-z]+\d*\s*-',
        r'-\s*(\d+)\s*-',
        r'^(\d+)\s*[-._]\s',
        r'Track\s*(\d+)',
        r'\[(\d+)\]',
        r'(?:^|[^\d])(\d{1,3})(?:[^\d]|$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, filename, re.IGNORECASE)
        if match:
            try:
                num = int(match.group(1))
                if 1 <= num <= 999:
                    return num
            except:
                pass
    return 0


class AudioFeatureExtractor:
    """Extract librosa features from audio files"""
    
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
    
    def extract(self, audio_path: str) -> Dict[str, float]:
        """Extract features relevant to Caretaker-style classification"""
        if not HAS_LIBROSA:
            return {}
        
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            duration = librosa.get_duration(y=y, sr=sr)
            
            features = {}
            
            # Spectral
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features["spectral_centroid_mean"] = float(np.mean(centroid))
            features["spectral_centroid_std"] = float(np.std(centroid))
            
            rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
            features["spectral_rolloff_mean"] = float(np.mean(rolloff))
            
            bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
            features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
            features["spectral_bandwidth_std"] = float(np.std(bandwidth))
            
            flatness = librosa.feature.spectral_flatness(y=y)[0]
            features["spectral_flatness_mean"] = float(np.mean(flatness))
            
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            features["spectral_contrast_mean"] = float(np.mean(contrast))
            
            # Band energy
            S = np.abs(librosa.stft(y))
            freqs = librosa.fft_frequencies(sr=sr)
            
            low_mask = freqs < 300
            mid_mask = (freqs >= 300) & (freqs < 2000)
            high_mask = freqs >= 2000
            
            total_energy = np.sum(S ** 2) + 1e-10
            features["low_band_ratio"] = float(np.sum(S[low_mask, :] ** 2) / total_energy)
            features["mid_band_ratio"] = float(np.sum(S[mid_mask, :] ** 2) / total_energy)
            features["high_band_ratio"] = float(np.sum(S[high_mask, :] ** 2) / total_energy)
            
            # Harmonic
            harmonic, percussive = librosa.effects.hpss(y)
            harmonic_energy = np.sum(harmonic ** 2)
            total_energy_time = np.sum(y ** 2) + 1e-10
            features["harmonic_ratio"] = float(harmonic_energy / total_energy_time)
            
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            features["chroma_mean"] = float(np.mean(chroma))
            features["chroma_std"] = float(np.mean(np.std(chroma, axis=1)))
            
            # Temporal
            rms = librosa.feature.rms(y=y)[0]
            features["rms_mean"] = float(np.mean(rms))
            features["rms_std"] = float(np.std(rms))
            
            rms_db = librosa.amplitude_to_db(rms + 1e-10)
            features["dynamic_range_db"] = float(np.max(rms_db) - np.percentile(rms_db, 10))
            
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features["zcr_mean"] = float(np.mean(zcr))
            features["zcr_std"] = float(np.std(zcr))
            
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            features["onset_strength_mean"] = float(np.mean(onset_env))
            features["onset_strength_std"] = float(np.std(onset_env))
            
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            if isinstance(tempo, np.ndarray):
                tempo = float(tempo[0]) if len(tempo) > 0 else 0.0
            features["tempo"] = float(tempo)
            
            # Texture
            spectral_flux = np.mean(np.diff(S, axis=1) ** 2)
            features["spectral_flux"] = float(spectral_flux)
            
            # MFCCs (reduced set for efficiency)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            for i in range(13):
                features[f"mfcc_{i}_mean"] = float(np.mean(mfccs[i]))
                features[f"mfcc_{i}_std"] = float(np.std(mfccs[i]))
            
            features["duration"] = duration
            
            return features
            
        except Exception as e:
            print(f"Feature extraction failed for {audio_path}: {e}")
            return {}


class CaretakerDataset:
    """Manages the labeled dataset"""
    
    def __init__(self, dataset_path: str = "./caretaker_dataset.json"):
        self.dataset_path = dataset_path
        self.entries: List[DatasetEntry] = []
        self.extractor = AudioFeatureExtractor()
        self.embedding_extractor = None
        self.load()
    
    def init_embedding_extractor(self):
        """Initialize embedding extractor (lazy loading)"""
        if self.embedding_extractor is None and HAS_EMBEDDINGS:
            try:
                self.embedding_extractor = CaretakerEmbeddingExtractor()
                return True
            except Exception as e:
                print(f"Failed to init embedding extractor: {e}")
                return False
        return self.embedding_extractor is not None
    
    def load(self):
        """Load dataset from file"""
        if os.path.exists(self.dataset_path):
            try:
                with open(self.dataset_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.entries = [DatasetEntry.from_dict(e) for e in data.get("entries", [])]
                print(f"Loaded {len(self.entries)} entries from {self.dataset_path}")
            except Exception as e:
                print(f"Failed to load dataset: {e}")
                self.entries = []
    
    def save(self):
        """Save dataset to file"""
        try:
            data = {
                "version": "3.0",
                "created": datetime.now().isoformat(),
                "entry_count": len(self.entries),
                "entries": [e.to_dict() for e in self.entries]
            }
            with open(self.dataset_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Failed to save dataset: {e}")
    
    def add(self, filepath: str, stage: int = 0, notes: str = "", 
            extract_features: bool = True, duration: float = 0.0,
            features: Dict[str, float] = None,
            embeddings: Dict[str, float] = None) -> DatasetEntry:
        """Add a new entry to the dataset"""
        for entry in self.entries:
            if entry.filepath == filepath:
                raise ValueError(f"File already in dataset: {filepath}")
        
        filename = os.path.basename(filepath)
        track_number = extract_track_number(filename)
        
        if duration == 0.0 and HAS_LIBROSA and os.path.exists(filepath):
            try:
                duration = librosa.get_duration(path=filepath)
            except:
                pass
        
        if features is None:
            features = {}
        if extract_features and not features and os.path.exists(filepath):
            features = self.extractor.extract(filepath)
        
        if embeddings is None:
            embeddings = {}
        
        entry = DatasetEntry(
            filepath=filepath,
            filename=filename,
            stage=stage,
            notes=notes,
            added_date=datetime.now().isoformat(),
            duration_seconds=duration,
            track_number=track_number,
            features=features,
            embeddings=embeddings
        )
        
        self.entries.append(entry)
        self.save()
        return entry
    
    def update(self, filepath: str, stage: Optional[int] = None, notes: Optional[str] = None):
        """Update an existing entry"""
        for entry in self.entries:
            if entry.filepath == filepath:
                if stage is not None:
                    entry.stage = stage
                if notes is not None:
                    entry.notes = notes
                self.save()
                return
        raise ValueError(f"Entry not found: {filepath}")
    
    def remove(self, filepath: str):
        """Remove an entry from the dataset"""
        self.entries = [e for e in self.entries if e.filepath != filepath]
        self.save()
    
    def extract_embeddings_for_entry(self, entry: DatasetEntry) -> bool:
        """Extract embeddings for a single entry"""
        if not self.init_embedding_extractor():
            return False
        
        if not os.path.exists(entry.filepath):
            return False
        
        try:
            result = self.embedding_extractor.extract(entry.filepath)
            if result['combined'] is not None:
                entry.embeddings = {
                    f"emb_{i}": float(v) 
                    for i, v in enumerate(result['combined'])
                }
                return True
        except Exception as e:
            print(f"Embedding extraction failed: {e}")
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        stats = {
            "total_entries": len(self.entries),
            "by_stage": {i: 0 for i in range(0, 7)},
            "by_group": {"A": 0, "B": 0, "C": 0, "D": 0},
            "total_duration_minutes": 0,
            "has_features": 0,
            "has_embeddings": 0,
        }
        
        for entry in self.entries:
            stats["by_stage"][entry.stage] = stats["by_stage"].get(entry.stage, 0) + 1
            if entry.stage > 0:
                group = STAGE_GROUPS.get(entry.stage)
                if group:
                    stats["by_group"][group] += 1
            stats["total_duration_minutes"] += entry.duration_seconds / 60
            if entry.features:
                stats["has_features"] += 1
            if entry.embeddings:
                stats["has_embeddings"] += 1
        
        stats["total_duration_minutes"] = round(stats["total_duration_minutes"], 1)
        stats["labeled"] = sum(stats["by_stage"][i] for i in range(1, 7))
        stats["unlabeled"] = stats["by_stage"][0]
        return stats
    
    def get_training_data(self, use_groups: bool = True, 
                          use_embeddings: bool = True) -> tuple:
        """
        Get feature matrix and labels for training.
        
        Args:
            use_groups: If True, use 4-class grouping (A, B, C, D)
            use_embeddings: If True, include embedding features
        
        Returns:
            (X, y, sample_weights, feature_names)
        """
        if not self.entries:
            return None, None, None, None
        
        # Determine feature keys
        feature_keys = None
        for entry in self.entries:
            if entry.features:
                feature_keys = sorted([k for k in entry.features.keys() if k != "duration"])
                break
        
        if not feature_keys:
            return None, None, None, None
        
        # Check for embeddings
        embedding_keys = None
        if use_embeddings:
            for entry in self.entries:
                if entry.embeddings:
                    embedding_keys = sorted(entry.embeddings.keys())
                    break
        
        all_keys = feature_keys.copy()
        if embedding_keys:
            all_keys.extend(embedding_keys)
        
        X = []
        y = []
        weights = []
        
        for entry in self.entries:
            if not entry.features or entry.stage == 0:
                continue
            
            # Feature vector
            row = [entry.features.get(k, 0.0) for k in feature_keys]
            
            # Add embeddings if available
            if embedding_keys:
                if entry.embeddings:
                    row.extend([entry.embeddings.get(k, 0.0) for k in embedding_keys])
                else:
                    row.extend([0.0] * len(embedding_keys))
            
            X.append(row)
            
            # Label
            if use_groups:
                group = STAGE_GROUPS.get(entry.stage, "A")
                y.append(GROUP_TO_INT[group])
            else:
                y.append(entry.stage)
            
            # Duration-based weight: sqrt(duration_minutes)
            duration_min = max(entry.duration_seconds / 60, 0.1)
            weight = math.sqrt(duration_min)
            weights.append(weight)
        
        if not X:
            return None, None, None, None
        
        # Normalize weights to sum to len(X)
        weights = np.array(weights)
        weights = weights / weights.sum() * len(weights)
        
        return np.array(X), np.array(y), weights, all_keys
    
    def import_csv(self, csv_path: str, extract_features: bool = False) -> int:
        """Import entries from a CSV file"""
        imported = 0
        
        with open(csv_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        if not lines:
            return 0
        
        header = lines[0].strip().split(",")
        header = [h.strip('"') for h in header]
        
        def find_col(names):
            for name in names:
                if name in header:
                    return header.index(name)
            return -1
        
        filepath_idx = find_col(["filepath", "path", "file"])
        filename_idx = find_col(["filename", "name"])
        stage_idx = find_col(["stage", "label"])
        notes_idx = find_col(["notes", "note", "comment"])
        duration_idx = find_col(["duration", "duration_seconds", "length"])
        
        if filepath_idx == -1 and filename_idx == -1:
            raise ValueError("CSV must have 'filepath' or 'filename' column")
        
        # Feature columns
        feature_columns = {}
        embedding_columns = {}
        for i, col in enumerate(header):
            if col.startswith("emb_"):
                embedding_columns[col] = i
            elif col not in ["filepath", "filename", "stage", "notes", "duration", 
                            "duration_seconds", "track_number"]:
                feature_columns[col] = i
        
        for line in lines[1:]:
            if not line.strip():
                continue
            
            # Parse CSV
            parts = []
            current = ""
            in_quotes = False
            for char in line:
                if char == '"':
                    in_quotes = not in_quotes
                elif char == ',' and not in_quotes:
                    parts.append(current.strip().strip('"'))
                    current = ""
                else:
                    current += char
            parts.append(current.strip().strip('"'))
            
            try:
                filepath = parts[filepath_idx] if filepath_idx >= 0 else ""
                filename = parts[filename_idx] if filename_idx >= 0 else os.path.basename(filepath)
                stage = int(parts[stage_idx]) if stage_idx >= 0 and parts[stage_idx] else 0
                notes = parts[notes_idx] if notes_idx >= 0 and notes_idx < len(parts) else ""
                duration = float(parts[duration_idx]) if duration_idx >= 0 and parts[duration_idx] else 0.0
                
                if any(e.filepath == filepath for e in self.entries):
                    continue
                
                # Features
                features = {}
                for col_name, col_idx in feature_columns.items():
                    if col_idx < len(parts) and parts[col_idx]:
                        try:
                            features[col_name] = float(parts[col_idx])
                        except:
                            pass
                
                # Embeddings
                embeddings = {}
                for col_name, col_idx in embedding_columns.items():
                    if col_idx < len(parts) and parts[col_idx]:
                        try:
                            embeddings[col_name] = float(parts[col_idx])
                        except:
                            pass
                
                self.add(
                    filepath=filepath,
                    stage=stage,
                    notes=notes,
                    duration=duration,
                    extract_features=extract_features,
                    features=features if features else None,
                    embeddings=embeddings if embeddings else None
                )
                imported += 1
                
            except Exception as e:
                print(f"Failed to parse line: {e}")
                continue
        
        return imported
    
    def export_csv(self, csv_path: str):
        """Export dataset to CSV"""
        if not self.entries:
            return
        
        feature_keys = set()
        embedding_keys = set()
        for entry in self.entries:
            feature_keys.update(entry.features.keys())
            embedding_keys.update(entry.embeddings.keys())
        feature_keys = sorted(feature_keys)
        embedding_keys = sorted(embedding_keys)
        
        with open(csv_path, "w", encoding="utf-8") as f:
            headers = ["filepath", "filename", "stage", "group", "notes", 
                      "duration", "track_number"] + feature_keys + embedding_keys
            f.write(",".join(headers) + "\n")
            
            for entry in self.entries:
                group = STAGE_GROUPS.get(entry.stage, "?") if entry.stage > 0 else "?"
                row = [
                    f'"{entry.filepath}"',
                    f'"{entry.filename}"',
                    str(entry.stage),
                    group,
                    f'"{entry.notes}"',
                    str(entry.duration_seconds),
                    str(entry.track_number),
                ]
                for k in feature_keys:
                    row.append(str(entry.features.get(k, "")))
                for k in embedding_keys:
                    row.append(str(entry.embeddings.get(k, "")))
                f.write(",".join(row) + "\n")


def open_with_external_player(filepath: str, player: str = "default") -> tuple:
    """Open audio file with external player"""
    system = platform.system()
    is_root = os.geteuid() == 0 if hasattr(os, 'geteuid') else False
    
    try:
        if player == "vlc":
            if is_root:
                try:
                    subprocess.Popen(["cvlc", "--play-and-exit", filepath], 
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return True, "Playing with cvlc"
                except FileNotFoundError:
                    return False, "VLC cannot run as root. Try mpv."
            else:
                if system == "Windows":
                    subprocess.Popen(["vlc", filepath])
                elif system == "Darwin":
                    subprocess.Popen(["open", "-a", "VLC", filepath])
                else:
                    subprocess.Popen(["vlc", filepath])
                return True, "Playing with VLC"
                
        elif player == "mpv":
            subprocess.Popen(["mpv", "--no-video", filepath],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, "Playing with mpv"
            
        elif player == "ffplay":
            subprocess.Popen(["ffplay", "-nodisp", "-autoexit", filepath],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, "Playing with ffplay"
            
        else:
            if system == "Windows":
                os.startfile(filepath)
            elif system == "Darwin":
                subprocess.Popen(["open", filepath])
            else:
                subprocess.Popen(["xdg-open", filepath])
            return True, "Opening with default player"
            
    except FileNotFoundError as e:
        return False, f"Player not found: {player}"
    except Exception as e:
        return False, f"Error: {e}"
    
    return True, "OK"


class DatasetBuilderApp:
    """GUI Application for building the dataset"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Caretaker Dataset Builder v3")
        self.root.geometry("1200x850")
        self.root.minsize(1000, 700)
        
        self.colors = {
            "bg": "#1a1a2e",
            "bg_secondary": "#16213e",
            "bg_input": "#0f0f1a",
            "accent": "#e94560",
            "accent_hover": "#ff6b6b",
            "text": "#eaeaea",
            "text_dim": "#888899",
            "success": "#4ade80",
            "warning": "#fbbf24",
            "info": "#60a5fa",
            "border": "#2a2a4a",
            "stage0": "#666666",
            "stage1": "#22c55e",
            "stage2": "#84cc16",
            "stage3": "#eab308",
            "stage4": "#f97316",
            "stage5": "#ef4444",
            "stage6": "#7c3aed",
            "groupA": "#22c55e",
            "groupB": "#eab308",
            "groupC": "#ef4444",
            "groupD": "#7c3aed",
        }
        
        self.root.configure(bg=self.colors["bg"])
        
        self.dataset = CaretakerDataset()
        
        self.sort_key = tk.StringVar(value="track_number")
        self.sort_reverse = tk.BooleanVar(value=False)
        self.use_groups = tk.BooleanVar(value=True)  # 4-class mode
        self.use_embeddings = tk.BooleanVar(value=HAS_EMBEDDINGS)
        
        self.current_entry: Optional[DatasetEntry] = None
        self.listbox_entries: List[DatasetEntry] = []
        
        self.setup_styles()
        self.create_ui()
        self.refresh_list()
    
    def setup_styles(self):
        """Configure ttk styles"""
        style = ttk.Style()
        style.theme_use("clam")
        
        style.configure("TCombobox",
                       fieldbackground=self.colors["bg_input"],
                       background=self.colors["bg_secondary"],
                       foreground=self.colors["text"])
    
    def create_ui(self):
        """Create the main UI"""
        main_frame = tk.Frame(self.root, bg=self.colors["bg"])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_frame = tk.Frame(main_frame, bg=self.colors["bg"])
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            title_frame,
            text="🎵 Caretaker Dataset Builder v3",
            font=("Segoe UI", 16, "bold"),
            bg=self.colors["bg"],
            fg=self.colors["text"]
        ).pack(side=tk.LEFT)
        
        # Embedding indicator
        emb_status = "🧠 Embeddings Ready" if HAS_EMBEDDINGS else "📊 Librosa Only"
        emb_color = self.colors["success"] if HAS_EMBEDDINGS else self.colors["warning"]
        tk.Label(
            title_frame,
            text=emb_status,
            font=("Segoe UI", 9),
            bg=self.colors["bg"],
            fg=emb_color
        ).pack(side=tk.LEFT, padx=20)
        
        self.stats_label = tk.Label(
            title_frame,
            text="",
            font=("Segoe UI", 10),
            bg=self.colors["bg"],
            fg=self.colors["text_dim"]
        )
        self.stats_label.pack(side=tk.RIGHT)
        
        # Paned window
        paned = tk.PanedWindow(main_frame, orient=tk.HORIZONTAL, bg=self.colors["bg"], sashwidth=5)
        paned.pack(fill=tk.BOTH, expand=True)
        
        # === LEFT PANEL ===
        left_frame = tk.Frame(paned, bg=self.colors["bg_secondary"])
        paned.add(left_frame, width=520)
        
        # Toolbar
        toolbar = tk.Frame(left_frame, bg=self.colors["bg_secondary"])
        toolbar.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Button(toolbar, text="+ Files", command=self.add_files,
                 bg=self.colors["accent"], fg="#fff", relief=tk.FLAT,
                 font=("Segoe UI", 10, "bold"), padx=10, pady=5).pack(side=tk.LEFT, padx=2)
        
        tk.Button(toolbar, text="+ Folder", command=self.add_folder,
                 bg=self.colors["bg_input"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 9), padx=8, pady=5).pack(side=tk.LEFT, padx=2)
        
        tk.Button(toolbar, text="📥 Import CSV", command=self.import_csv,
                 bg=self.colors["bg_input"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 9), padx=8, pady=5).pack(side=tk.LEFT, padx=2)
        
        tk.Button(toolbar, text="🗑️", command=self.remove_selected,
                 bg=self.colors["bg_input"], fg=self.colors["accent"], relief=tk.FLAT,
                 font=("Segoe UI", 9), padx=8, pady=5).pack(side=tk.RIGHT, padx=2)
        
        # Filter/Sort row
        filter_frame = tk.Frame(left_frame, bg=self.colors["bg_secondary"])
        filter_frame.pack(fill=tk.X, padx=5, pady=2)
        
        tk.Label(filter_frame, text="Filter:", bg=self.colors["bg_secondary"],
                fg=self.colors["text_dim"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        
        self.filter_var = tk.StringVar(value="All")
        filter_options = ["All", "Unlabeled", "No Embeddings"] + [f"Stage {i}" for i in range(1, 7)] + ["Group A", "Group B", "Group C", "Group D"]
        filter_combo = ttk.Combobox(filter_frame, textvariable=self.filter_var,
                                    values=filter_options, width=12, state="readonly")
        filter_combo.pack(side=tk.LEFT, padx=5)
        filter_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())
        
        tk.Label(filter_frame, text="Sort:", bg=self.colors["bg_secondary"],
                fg=self.colors["text_dim"], font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(10, 0))
        
        sort_options = ["track_number", "filename", "duration", "stage", "date_added"]
        sort_combo = ttk.Combobox(filter_frame, textvariable=self.sort_key,
                                  values=sort_options, width=12, state="readonly")
        sort_combo.pack(side=tk.LEFT, padx=5)
        sort_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())
        
        tk.Checkbutton(filter_frame, text="Rev", variable=self.sort_reverse,
                      command=self.refresh_list, bg=self.colors["bg_secondary"],
                      fg=self.colors["text"], selectcolor=self.colors["bg_input"],
                      font=("Segoe UI", 9)).pack(side=tk.LEFT)
        
        # Listbox
        list_container = tk.Frame(left_frame, bg=self.colors["bg_secondary"])
        list_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        scrollbar = tk.Scrollbar(list_container)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.file_listbox = tk.Listbox(
            list_container,
            font=("Consolas", 10),
            bg=self.colors["bg_input"],
            fg=self.colors["text"],
            selectbackground=self.colors["accent"],
            relief=tk.FLAT,
            activestyle="none",
            yscrollcommand=scrollbar.set
        )
        self.file_listbox.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.file_listbox.yview)
        
        self.file_listbox.bind("<<ListboxSelect>>", self.on_select)
        self.file_listbox.bind("<Double-1>", lambda e: self.play_external("mpv"))
        
        # === RIGHT PANEL ===
        right_frame = tk.Frame(paned, bg=self.colors["bg"])
        paned.add(right_frame)
        
        # File info
        info_frame = tk.LabelFrame(right_frame, text="Selected File",
                                   bg=self.colors["bg"], fg=self.colors["text"], font=("Segoe UI", 10))
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.file_info_label = tk.Label(info_frame, text="No file selected\n\nDouble-click to play with mpv",
                                        bg=self.colors["bg"], fg=self.colors["text_dim"],
                                        font=("Consolas", 10), wraplength=500, justify=tk.LEFT)
        self.file_info_label.pack(anchor=tk.W, padx=10, pady=5)
        
        # Playback
        playback_frame = tk.Frame(info_frame, bg=self.colors["bg"])
        playback_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.play_mpv_btn = tk.Button(playback_frame, text="▶ mpv",
                                      command=lambda: self.play_external("mpv"),
                                      bg=self.colors["success"], fg="#fff", relief=tk.FLAT,
                                      font=("Segoe UI", 10), padx=12, pady=5, state=tk.DISABLED)
        self.play_mpv_btn.pack(side=tk.LEFT, padx=2)
        
        self.play_vlc_btn = tk.Button(playback_frame, text="▶ VLC",
                                      command=lambda: self.play_external("vlc"),
                                      bg=self.colors["bg_input"], fg=self.colors["text"], relief=tk.FLAT,
                                      font=("Segoe UI", 10), padx=12, pady=5, state=tk.DISABLED)
        self.play_vlc_btn.pack(side=tk.LEFT, padx=2)
        
        self.play_default_btn = tk.Button(playback_frame, text="▶ Default",
                                          command=lambda: self.play_external("default"),
                                          bg=self.colors["bg_input"], fg=self.colors["text"], relief=tk.FLAT,
                                          font=("Segoe UI", 10), padx=10, pady=5, state=tk.DISABLED)
        self.play_default_btn.pack(side=tk.LEFT, padx=2)
        
        tk.Button(playback_frame, text="📂 Folder", command=self.show_in_folder,
                 bg=self.colors["bg_input"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 9), padx=10, pady=5).pack(side=tk.LEFT, padx=2)
        
        # Stage
        stage_frame = tk.LabelFrame(right_frame, text="Stage Label (6-class → 4-class grouping)",
                                    bg=self.colors["bg"], fg=self.colors["text"], font=("Segoe UI", 10))
        stage_frame.pack(fill=tk.X, padx=5, pady=5)
        
        stage_btn_frame = tk.Frame(stage_frame, bg=self.colors["bg"])
        stage_btn_frame.pack(pady=10)
        
        self.stage_var = tk.IntVar(value=0)
        
        for i in range(1, 7):
            tk.Radiobutton(
                stage_btn_frame, text=f" {i} ", variable=self.stage_var, value=i,
                command=self.on_stage_change, bg=self.colors["bg"],
                fg=self.colors[f"stage{i}"], selectcolor=self.colors["bg_input"],
                activebackground=self.colors["bg"], font=("Segoe UI", 14, "bold"),
                indicatoron=False, padx=15, pady=8
            ).pack(side=tk.LEFT, padx=3)
        
        # Group labels
        group_label_frame = tk.Frame(stage_frame, bg=self.colors["bg"])
        group_label_frame.pack(pady=(0, 10))
        
        tk.Label(group_label_frame, text="Group A", bg=self.colors["bg"], 
                fg=self.colors["groupA"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 30))
        tk.Label(group_label_frame, text="Group B", bg=self.colors["bg"], 
                fg=self.colors["groupB"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 15))
        tk.Label(group_label_frame, text="Group C", bg=self.colors["bg"], 
                fg=self.colors["groupC"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 20))
        tk.Label(group_label_frame, text="Group D", bg=self.colors["bg"], 
                fg=self.colors["groupD"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        
        tk.Label(stage_frame, text="A: Clear (1-2)  |  B: Transitional (3)  |  C: Chaotic (4-5)  |  D: Ambient (6)",
                bg=self.colors["bg"], fg=self.colors["text_dim"], font=("Segoe UI", 9)).pack(pady=(0, 10))
        
        # Notes
        notes_frame = tk.LabelFrame(right_frame, text="Notes",
                                    bg=self.colors["bg"], fg=self.colors["text"], font=("Segoe UI", 10))
        notes_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.notes_text = tk.Text(notes_frame, height=2, font=("Consolas", 10),
                                  bg=self.colors["bg_input"], fg=self.colors["text"],
                                  insertbackground=self.colors["text"], relief=tk.FLAT, padx=10, pady=10)
        self.notes_text.pack(fill=tk.X, padx=5, pady=5)
        self.notes_text.bind("<KeyRelease>", self.on_notes_change)
        
        # Features/Embeddings
        features_frame = tk.LabelFrame(right_frame, text="Features & Embeddings",
                                       bg=self.colors["bg"], fg=self.colors["text"], font=("Segoe UI", 10))
        features_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.features_text = scrolledtext.ScrolledText(features_frame, height=8, font=("Consolas", 9),
                                                       bg=self.colors["bg_input"], fg=self.colors["text_dim"],
                                                       relief=tk.FLAT, padx=10, pady=10)
        self.features_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.features_text.config(state=tk.DISABLED)
        
        # Bottom toolbar
        bottom_frame = tk.Frame(main_frame, bg=self.colors["bg"])
        bottom_frame.pack(fill=tk.X, pady=10)
        
        # Left buttons
        tk.Button(bottom_frame, text="📊 Stats", command=self.show_stats,
                 bg=self.colors["bg_secondary"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 10), padx=12, pady=8).pack(side=tk.LEFT, padx=2)
        
        tk.Button(bottom_frame, text="📁 Export CSV", command=self.export_csv,
                 bg=self.colors["bg_secondary"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 10), padx=12, pady=8).pack(side=tk.LEFT, padx=2)
        
        tk.Button(bottom_frame, text="🔄 Extract Librosa", command=self.reextract_features,
                 bg=self.colors["bg_secondary"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 10), padx=12, pady=8).pack(side=tk.LEFT, padx=2)
        
        if HAS_EMBEDDINGS:
            tk.Button(bottom_frame, text="🧠 Extract Embeddings", command=self.extract_embeddings,
                     bg=self.colors["info"], fg="#fff", relief=tk.FLAT,
                     font=("Segoe UI", 10), padx=12, pady=8).pack(side=tk.LEFT, padx=2)
        
        tk.Button(bottom_frame, text="#️⃣ Fix Track #s", command=self.fix_track_numbers,
                 bg=self.colors["bg_secondary"], fg=self.colors["text"], relief=tk.FLAT,
                 font=("Segoe UI", 10), padx=10, pady=8).pack(side=tk.LEFT, padx=2)
        
        # Right buttons (training)
        if HAS_SKLEARN:
            tk.Button(bottom_frame, text="🔮 Predict", command=self.predict_unlabeled,
                     bg=self.colors["warning"], fg="#000", relief=tk.FLAT,
                     font=("Segoe UI", 10), padx=12, pady=8).pack(side=tk.RIGHT, padx=2)
            
            tk.Button(bottom_frame, text="🧠 Train (4-class)", command=self.train_classifier,
                     bg=self.colors["success"], fg="#fff", relief=tk.FLAT,
                     font=("Segoe UI", 10, "bold"), padx=15, pady=8).pack(side=tk.RIGHT, padx=2)
        
        # Status
        self.status_var = tk.StringVar(value="Ready - Data stored in: caretaker_dataset.json")
        tk.Label(main_frame, textvariable=self.status_var, bg=self.colors["bg"],
                fg=self.colors["text_dim"], font=("Segoe UI", 9), anchor=tk.W).pack(fill=tk.X)
        
        self.update_stats_label()
    
    def get_sorted_filtered_entries(self) -> List[DatasetEntry]:
        """Get entries sorted and filtered"""
        entries = self.dataset.entries.copy()
        
        filter_val = self.filter_var.get()
        if filter_val == "Unlabeled":
            entries = [e for e in entries if e.stage == 0]
        elif filter_val == "No Embeddings":
            entries = [e for e in entries if not e.embeddings]
        elif filter_val.startswith("Stage "):
            stage_num = int(filter_val.split()[1])
            entries = [e for e in entries if e.stage == stage_num]
        elif filter_val.startswith("Group "):
            group = filter_val.split()[1]
            entries = [e for e in entries if e.get_group() == group]
        
        sort_key = self.sort_key.get()
        reverse = self.sort_reverse.get()
        
        if sort_key == "filename":
            entries.sort(key=lambda e: e.filename.lower(), reverse=reverse)
        elif sort_key == "track_number":
            entries.sort(key=lambda e: (e.track_number, e.filename.lower()), reverse=reverse)
        elif sort_key == "duration":
            entries.sort(key=lambda e: e.duration_seconds, reverse=reverse)
        elif sort_key == "stage":
            entries.sort(key=lambda e: (e.stage, e.filename.lower()), reverse=reverse)
        elif sort_key == "date_added":
            entries.sort(key=lambda e: e.added_date, reverse=reverse)
        
        return entries
    
    def refresh_list(self):
        """Refresh the file listbox"""
        self.file_listbox.delete(0, tk.END)
        self.listbox_entries = self.get_sorted_filtered_entries()
        
        for entry in self.listbox_entries:
            stage_str = f"[{entry.stage}]" if entry.stage else "[?]"
            group_str = f"({entry.get_group()})" if entry.get_group() else "(·)"
            track_str = f"#{entry.track_number:02d}" if entry.track_number else "#--"
            duration_str = f"{entry.duration_seconds/60:.1f}m"
            emb_str = "🧠" if entry.embeddings else "  "
            
            name = entry.filename[:32] + "..." if len(entry.filename) > 35 else entry.filename
            display = f"{stage_str}{group_str} {track_str} {duration_str:>6} {emb_str} {name}"
            
            self.file_listbox.insert(tk.END, display)
            
            idx = self.file_listbox.size() - 1
            color = self.colors.get(f"stage{entry.stage}", self.colors["stage0"])
            self.file_listbox.itemconfig(idx, fg=color)
        
        self.update_stats_label()
    
    def update_stats_label(self):
        """Update stats label"""
        stats = self.dataset.get_stats()
        group_counts = " | ".join([f"{g}:{stats['by_group'][g]}" for g in ["A", "B", "C", "D"]])
        emb_pct = (stats['has_embeddings'] / stats['total_entries'] * 100) if stats['total_entries'] > 0 else 0
        self.stats_label.config(
            text=f"Total: {stats['total_entries']} | Labeled: {stats['labeled']} | Groups: {group_counts} | Emb: {emb_pct:.0f}%"
        )
    
    def on_select(self, event):
        """Handle file selection"""
        selection = self.file_listbox.curselection()
        if not selection:
            return
        
        idx = selection[0]
        if idx < len(self.listbox_entries):
            self.current_entry = self.listbox_entries[idx]
            e = self.current_entry
            
            duration_min = e.duration_seconds / 60
            group = e.get_group() or "?"
            emb_status = "✓ Has embeddings" if e.embeddings else "✗ No embeddings"
            
            self.file_info_label.config(
                text=f"📄 {e.filename}\n"
                     f"🎵 Track #{e.track_number}  |  ⏱️ {duration_min:.1f} min  |  Stage {e.stage} → Group {group}\n"
                     f"🧠 {emb_status}\n"
                     f"📁 {e.filepath}"
            )
            
            self.stage_var.set(e.stage)
            
            self.notes_text.delete("1.0", tk.END)
            self.notes_text.insert("1.0", e.notes)
            
            # Display features and embeddings
            self.features_text.config(state=tk.NORMAL)
            self.features_text.delete("1.0", tk.END)
            
            lines = []
            
            if e.features:
                f = e.features
                lines.append("═══ LIBROSA FEATURES ═══")
                lines.append(f"  Duration:       {f.get('duration', 0):.1f} sec")
                lines.append(f"  Tempo:          {f.get('tempo', 0):.0f} BPM")
                lines.append(f"  Dynamic Range:  {f.get('dynamic_range_db', 0):.1f} dB")
                lines.append(f"  Harmonic Ratio: {f.get('harmonic_ratio', 0):.3f}")
                lines.append(f"  Spectral Contrast: {f.get('spectral_contrast_mean', 0):.2f}")
                lines.append("")
                lines.append("  Band Energy:")
                lines.append(f"    Low (<300Hz):   {f.get('low_band_ratio', 0)*100:5.1f}%")
                lines.append(f"    Mid (0.3-2kHz): {f.get('mid_band_ratio', 0)*100:5.1f}%")
                lines.append(f"    High (>2kHz):   {f.get('high_band_ratio', 0)*100:5.1f}%")
            else:
                lines.append("⚠️ No librosa features extracted")
            
            lines.append("")
            
            if e.embeddings:
                lines.append(f"═══ EMBEDDINGS ({len(e.embeddings)} dims) ═══")
                # Show first few embedding values
                emb_vals = list(e.embeddings.values())[:10]
                lines.append(f"  First 10: {[f'{v:.3f}' for v in emb_vals]}")
                lines.append(f"  Mean: {np.mean(list(e.embeddings.values())):.4f}")
                lines.append(f"  Std:  {np.std(list(e.embeddings.values())):.4f}")
            else:
                lines.append("⚠️ No embeddings extracted")
                lines.append("   Click '🧠 Extract Embeddings' to add")
            
            self.features_text.insert("1.0", "\n".join(lines))
            self.features_text.config(state=tk.DISABLED)
            
            # Enable playback buttons
            for btn in [self.play_mpv_btn, self.play_vlc_btn, self.play_default_btn]:
                btn.config(state=tk.NORMAL)
    
    def on_stage_change(self):
        """Handle stage change"""
        if self.current_entry:
            new_stage = self.stage_var.get()
            self.dataset.update(self.current_entry.filepath, stage=new_stage)
            self.current_entry.stage = new_stage
            self.refresh_list()
    
    def on_notes_change(self, event):
        """Handle notes change"""
        if self.current_entry:
            notes = self.notes_text.get("1.0", tk.END).strip()
            self.dataset.update(self.current_entry.filepath, notes=notes)
            self.current_entry.notes = notes
    
    def play_external(self, player: str):
        """Play with external player"""
        if not self.current_entry:
            return
        
        success, msg = open_with_external_player(self.current_entry.filepath, player)
        self.status_var.set(msg)
    
    def show_in_folder(self):
        """Open file location"""
        if not self.current_entry:
            return
        
        folder = os.path.dirname(self.current_entry.filepath)
        system = platform.system()
        
        try:
            if system == "Windows":
                subprocess.Popen(["explorer", folder])
            elif system == "Darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            self.status_var.set(f"Error: {e}")
    
    def add_files(self):
        """Add individual files"""
        filepaths = filedialog.askopenfilenames(
            title="Select Audio Files",
            filetypes=[("Audio files", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.opus")]
        )
        
        added = 0
        for fp in filepaths:
            try:
                self.dataset.add(fp, extract_features=HAS_LIBROSA)
                added += 1
            except ValueError:
                pass
        
        self.refresh_list()
        self.status_var.set(f"✓ Added {added} files")
    
    def add_folder(self):
        """Add folder recursively"""
        folder = filedialog.askdirectory(title="Select Folder")
        if not folder:
            return
        
        extensions = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
        added = 0
        
        for root, dirs, files in os.walk(folder):
            for file in files:
                if os.path.splitext(file)[1].lower() in extensions:
                    fp = os.path.join(root, file)
                    try:
                        self.dataset.add(fp, extract_features=False)
                        added += 1
                    except ValueError:
                        pass
        
        self.refresh_list()
        self.status_var.set(f"✓ Added {added} files (features not extracted yet)")
    
    def remove_selected(self):
        """Remove selected entry"""
        if not self.current_entry:
            return
        
        if messagebox.askyesno("Confirm", f"Remove {self.current_entry.filename}?"):
            self.dataset.remove(self.current_entry.filepath)
            self.current_entry = None
            self.refresh_list()
    
    def import_csv(self):
        """Import from CSV"""
        filepath = filedialog.askopenfilename(
            title="Import CSV",
            filetypes=[("CSV files", "*.csv")]
        )
        
        if filepath:
            try:
                imported = self.dataset.import_csv(filepath, extract_features=False)
                self.refresh_list()
                self.status_var.set(f"✓ Imported {imported} entries")
                messagebox.showinfo("Import Complete", f"Imported {imported} entries")
            except Exception as e:
                messagebox.showerror("Import Error", str(e))
    
    def export_csv(self):
        """Export to CSV"""
        filepath = filedialog.asksaveasfilename(
            title="Export CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        
        if filepath:
            self.dataset.export_csv(filepath)
            self.status_var.set(f"✓ Exported to {filepath}")
            messagebox.showinfo("Success", f"Exported {len(self.dataset.entries)} entries")
    
    def show_stats(self):
        """Show dataset statistics"""
        stats = self.dataset.get_stats()
        
        msg = f"""═══════════════════════════════════════════
           DATASET STATISTICS
═══════════════════════════════════════════

📁 Total Entries:     {stats['total_entries']}
✓  Labeled:          {stats['labeled']}
?  Unlabeled:        {stats['unlabeled']}
⏱️  Total Duration:   {stats['total_duration_minutes']:.1f} minutes
🔬 With Features:    {stats['has_features']}
🧠 With Embeddings:  {stats['has_embeddings']}

📊 BY STAGE (6-class):
"""
        for i in range(1, 7):
            count = stats['by_stage'][i]
            bar = "█" * min(count, 25)
            group = STAGE_GROUPS[i]
            msg += f"   Stage {i} (→{group}): {bar} {count}\n"
        
        msg += f"""
📊 BY GROUP (4-class):
   Group A (1-2): {stats['by_group']['A']} samples
   Group B (3):   {stats['by_group']['B']} samples
   Group C (4-5): {stats['by_group']['C']} samples
   Group D (6):   {stats['by_group']['D']} samples

═══════════════════════════════════════════"""
        
        messagebox.showinfo("Dataset Statistics", msg)
    
    def reextract_features(self):
        """Re-extract librosa features"""
        if not HAS_LIBROSA:
            messagebox.showerror("Error", "librosa not installed")
            return
        
        count = len(self.dataset.entries)
        if not messagebox.askyesno("Confirm", f"Re-extract librosa features for {count} files?\n\nThis may take several minutes."):
            return
        
        def do_extraction():
            for i, entry in enumerate(self.dataset.entries):
                self.status_var.set(f"🔄 Extracting {i+1}/{count}...")
                self.root.update()
                
                entry.track_number = extract_track_number(entry.filename)
                
                if os.path.exists(entry.filepath):
                    features = self.dataset.extractor.extract(entry.filepath)
                    entry.features = features
            
            self.dataset.save()
            self.status_var.set("✓ Librosa extraction complete")
            self.refresh_list()
        
        threading.Thread(target=do_extraction, daemon=True).start()
    
    def extract_embeddings(self):
        """Extract CLAP/EnCodec embeddings for all entries"""
        if not HAS_EMBEDDINGS:
            messagebox.showerror("Error", "Embedding models not available.\n\nInstall with: pip install msclap audiocraft torch torchaudio")
            return
        
        # Count entries without embeddings
        missing = [e for e in self.dataset.entries if not e.embeddings and os.path.exists(e.filepath)]
        
        if not missing:
            messagebox.showinfo("Info", "All entries already have embeddings!")
            return
        
        if not messagebox.askyesno("Extract Embeddings", 
                                  f"Extract embeddings for {len(missing)} files?\n\n"
                                  "This requires loading CLAP/EnCodec models and may take a while."):
            return
        
        def do_extraction():
            self.status_var.set("Loading embedding models...")
            self.root.update()
            
            if not self.dataset.init_embedding_extractor():
                self.status_var.set("Failed to load embedding models")
                return
            
            for i, entry in enumerate(missing):
                self.status_var.set(f"🧠 Embedding {i+1}/{len(missing)}: {entry.filename[:30]}...")
                self.root.update()
                
                if self.dataset.extract_embeddings_for_entry(entry):
                    pass  # Success
            
            self.dataset.save()
            self.status_var.set(f"✓ Extracted embeddings for {len(missing)} files")
            self.refresh_list()
        
        threading.Thread(target=do_extraction, daemon=True).start()
    
    def fix_track_numbers(self):
        """Re-extract track numbers from filenames"""
        fixed = 0
        for entry in self.dataset.entries:
            old_num = entry.track_number
            new_num = extract_track_number(entry.filename)
            if new_num != old_num:
                entry.track_number = new_num
                fixed += 1
        
        self.dataset.save()
        self.refresh_list()
        
        messagebox.showinfo("Track Numbers Fixed", f"Updated {fixed} track numbers.")
        self.status_var.set(f"✓ Fixed {fixed} track numbers")
    
    def train_classifier(self):
        """Train 4-class classifier with duration weighting"""
        if not HAS_SKLEARN:
            messagebox.showerror("Error", "scikit-learn not installed")
            return
        
        stats = self.dataset.get_stats()
        labeled = stats['labeled']
        has_emb = stats['has_embeddings']
        
        if labeled < 10:
            messagebox.showwarning(
                "Not Enough Data",
                f"You have {labeled} labeled entries.\n\n"
                "Need at least 10 to train (50+ recommended)."
            )
            return
        
        use_emb = has_emb >= 10  # Only use embeddings if enough entries have them
        
        proceed = messagebox.askyesno(
            "🧠 Train 4-Class Classifier",
            f"Training on {labeled} labeled entries.\n\n"
            f"MODE: 4-class grouping (A/B/C/D)\n"
            f"EMBEDDINGS: {'Yes (' + str(has_emb) + ' entries)' if use_emb else 'No (not enough data)'}\n"
            f"WEIGHTING: Duration-based (sqrt)\n\n"
            "Group A: Stages 1-2 (Clear)\n"
            "Group B: Stage 3 (Transitional)\n"
            "Group C: Stages 4-5 (Chaotic)\n"
            "Group D: Stage 6 (Ambient)\n\n"
            "Continue?"
        )
        
        if not proceed:
            return
        
        self.status_var.set("🧠 Training classifier...")
        self.root.update()
        
        try:
            X, y, weights, feature_names = self.dataset.get_training_data(
                use_groups=True, 
                use_embeddings=use_emb
            )
            
            if X is None or len(X) < 10:
                messagebox.showerror("Error", "Not enough data with features.")
                return
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15)
            
            cv_folds = min(5, len(X) // 4)
            scores = cross_val_score(clf, X_scaled, y, cv=cv_folds, sample_weight=weights[:len(X)])
            
            # Train final model
            clf.fit(X_scaled, y, sample_weight=weights)
            
            model_data = {
                "classifier": clf,
                "scaler": scaler,
                "feature_names": feature_names,
                "accuracy": float(np.mean(scores)),
                "trained_on": len(X),
                "trained_date": datetime.now().isoformat(),
                "mode": "4-class",
                "use_embeddings": use_emb,
                "group_mapping": GROUP_TO_INT,
            }
            
            model_path = "./caretaker_classifier_v3.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(model_data, f)
            
            # Results
            msg = f"""════════════════════════════════════════
      4-CLASS TRAINING COMPLETE! 🎉
════════════════════════════════════════

📊 Training Samples: {len(X)}
🧠 Using Embeddings: {'Yes' if use_emb else 'No'}
⚖️  Duration Weighting: Enabled
🔄 Cross-validation: {cv_folds}-fold
✓  Accuracy: {np.mean(scores)*100:.1f}% (±{np.std(scores)*100:.1f}%)

📦 Classes:
   Group A (1-2): Clear music
   Group B (3):   Transitional
   Group C (4-5): Chaotic
   Group D (6):   Ambient

🔝 TOP 10 IMPORTANT FEATURES:
"""
            importances = sorted(zip(feature_names, clf.feature_importances_), 
                                key=lambda x: x[1], reverse=True)
            for name, imp in importances[:10]:
                bar = "█" * int(imp * 40)
                msg += f"   {name[:25]:25s} {bar} {imp:.3f}\n"
            
            msg += f"""
════════════════════════════════════════
💾 Saved to: {model_path}
════════════════════════════════════════"""
            
            messagebox.showinfo("Training Complete", msg)
            self.status_var.set(f"✓ Model trained - {np.mean(scores)*100:.1f}% accuracy")
            
        except Exception as e:
            messagebox.showerror("Training Error", str(e))
            self.status_var.set("Training failed")
    
    def predict_unlabeled(self):
        """Predict stages for unlabeled entries"""
        model_path = "./caretaker_classifier_v3.pkl"
        
        # Try v3 first, then v2
        if not os.path.exists(model_path):
            model_path = "./caretaker_classifier.pkl"
        
        if not os.path.exists(model_path):
            messagebox.showwarning("No Model", "No trained model found.\n\nClick '🧠 Train' first.")
            return
        
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)
        
        clf = model_data["classifier"]
        scaler = model_data["scaler"]
        feature_names = model_data["feature_names"]
        is_4class = model_data.get("mode") == "4-class"
        use_emb = model_data.get("use_embeddings", False)
        
        # Find unlabeled entries with features
        unlabeled = [e for e in self.dataset.entries 
                    if e.stage == 0 and e.features]
        
        if not unlabeled:
            messagebox.showinfo("Info", "No unlabeled entries with features to predict.")
            return
        
        predicted = 0
        for entry in unlabeled:
            # Build feature vector
            row = [entry.features.get(k, 0.0) for k in feature_names if not k.startswith("emb_")]
            
            # Add embeddings if model uses them
            if use_emb:
                emb_keys = [k for k in feature_names if k.startswith("emb_")]
                if entry.embeddings:
                    row.extend([entry.embeddings.get(k, 0.0) for k in emb_keys])
                else:
                    row.extend([0.0] * len(emb_keys))
            
            if len(row) != len(feature_names):
                continue
            
            X = scaler.transform([row])
            pred = clf.predict(X)[0]
            
            if is_4class:
                # Convert group to representative stage
                group = INT_TO_GROUP[pred]
                stage_map = {"A": 1, "B": 3, "C": 4, "D": 6}
                entry.stage = stage_map[group]
            else:
                entry.stage = pred
            
            predicted += 1
        
        self.dataset.save()
        self.refresh_list()
        
        messagebox.showinfo("Prediction Complete", 
                           f"Predicted {predicted} entries.\n\n"
                           "Review and adjust as needed!")
        self.status_var.set(f"✓ Predicted {predicted} entries")


def main():
    root = tk.Tk()
    app = DatasetBuilderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
