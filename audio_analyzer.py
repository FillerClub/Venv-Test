#!/usr/bin/env python3
"""
Audio Analyzer Module
Extracts audio features for AI companion analysis, with focus on
detecting characteristics common in Caretaker-style degraded audio.
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List
import warnings

# Suppress librosa warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import numpy as np
    import librosa
    import librosa.display
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install numpy librosa")
    exit(1)


@dataclass
class AudioFeatures:
    """Container for extracted audio features"""
    # Basic info
    filename: str
    duration_seconds: float
    sample_rate: int
    
    # Spectral features (0-1 normalized where applicable)
    spectral_centroid_mean: float      # Brightness (higher = brighter)
    spectral_centroid_std: float       # Brightness variation
    spectral_rolloff_mean: float       # High-frequency content
    spectral_rolloff_std: float
    spectral_bandwidth_mean: float     # Frequency spread
    spectral_flatness_mean: float      # Noise-like vs tonal (0=tonal, 1=noise)
    
    # Energy features
    rms_mean: float                    # Average loudness
    rms_std: float                     # Dynamic range indicator
    dynamic_range_db: float            # Peak to quiet ratio
    
    # Rhythm features
    tempo_bpm: float                   # Estimated tempo
    beat_strength: float               # How prominent the beat is (0-1)
    
    # Degradation indicators (Caretaker-relevant)
    high_freq_ratio: float             # Ratio of high to low frequency energy
    noise_floor_db: float              # Estimated noise floor
    zero_crossing_rate: float          # Can indicate distortion/noise
    
    # Mood/texture indicators
    chroma_complexity: float           # Harmonic complexity
    onset_density: float               # Events per second
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    def get_summary(self) -> str:
        """Human-readable summary for the AI companion"""
        lines = [
            f"Audio Analysis: {self.filename}",
            f"Duration: {self.duration_seconds:.1f}s at {self.sample_rate}Hz",
            "",
            "=== Spectral Character ===",
            f"Brightness: {self._describe_level(self.spectral_centroid_mean, 0.3, 0.6)}",
            f"High-frequency content: {self._describe_level(self.high_freq_ratio, 0.2, 0.4)}",
            f"Tonal vs Noisy: {self._describe_tonal(self.spectral_flatness_mean)}",
            "",
            "=== Dynamics ===",
            f"Overall loudness: {self._describe_level(self.rms_mean, 0.1, 0.3)}",
            f"Dynamic range: {self.dynamic_range_db:.1f}dB ({self._describe_dynamics(self.dynamic_range_db)})",
            "",
            "=== Rhythm ===",
            f"Tempo: {self.tempo_bpm:.0f} BPM",
            f"Beat prominence: {self._describe_level(self.beat_strength, 0.3, 0.6)}",
            f"Event density: {self.onset_density:.1f} events/sec",
            "",
            "=== Degradation Indicators ===",
            f"Noise floor: {self.noise_floor_db:.1f}dB",
            f"High-freq loss: {self._describe_hf_loss(self.high_freq_ratio)}",
        ]
        return "\n".join(lines)
    
    def _describe_level(self, val: float, low_thresh: float, high_thresh: float) -> str:
        if val < low_thresh:
            return f"low ({val:.2f})"
        elif val < high_thresh:
            return f"moderate ({val:.2f})"
        else:
            return f"high ({val:.2f})"
    
    def _describe_tonal(self, flatness: float) -> str:
        if flatness < 0.1:
            return f"very tonal/harmonic ({flatness:.3f})"
        elif flatness < 0.3:
            return f"mostly tonal ({flatness:.3f})"
        elif flatness < 0.6:
            return f"mixed tonal/noisy ({flatness:.3f})"
        else:
            return f"noise-like ({flatness:.3f})"
    
    def _describe_dynamics(self, db_range: float) -> str:
        if db_range < 10:
            return "heavily compressed"
        elif db_range < 20:
            return "moderately compressed"
        elif db_range < 40:
            return "natural dynamics"
        else:
            return "wide dynamic range"
    
    def _describe_hf_loss(self, hf_ratio: float) -> str:
        if hf_ratio > 0.4:
            return f"minimal ({hf_ratio:.2f})"
        elif hf_ratio > 0.25:
            return f"slight rolloff ({hf_ratio:.2f})"
        elif hf_ratio > 0.1:
            return f"noticeable loss ({hf_ratio:.2f})"
        else:
            return f"severe high-freq loss ({hf_ratio:.2f})"


class AudioAnalyzer:
    """Analyzes audio files and extracts features"""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize analyzer.
        
        Args:
            sample_rate: Target sample rate for analysis (22050 is librosa default)
        """
        self.sample_rate = sample_rate
    
    def analyze(self, audio_path: str) -> AudioFeatures:
        """
        Analyze an audio file and extract features.
        
        Args:
            audio_path: Path to audio file (wav, mp3, flac, etc.)
            
        Returns:
            AudioFeatures object with all extracted features
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        duration = librosa.get_duration(y=y, sr=sr)
        
        # === Spectral Features ===
        
        # Spectral centroid (brightness)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        # Normalize to 0-1 range (typical range is 0-8000Hz, normalize by nyquist)
        centroid_normalized = spectral_centroid / (sr / 2)
        
        # Spectral rolloff (frequency below which 85% of energy exists)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
        rolloff_normalized = spectral_rolloff / (sr / 2)
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        bandwidth_normalized = spectral_bandwidth / (sr / 2)
        
        # Spectral flatness (0 = tonal, 1 = noise-like)
        spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
        
        # === Energy Features ===
        
        # RMS energy
        rms = librosa.feature.rms(y=y)[0]
        
        # Dynamic range
        rms_db = librosa.amplitude_to_db(rms + 1e-10)
        dynamic_range = float(np.max(rms_db) - np.percentile(rms_db, 10))
        
        # === Rhythm Features ===
        
        # Tempo and beat strength
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        # Handle both old (float) and new (array) librosa return types
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo[0]) if len(tempo) > 0 else 120.0
        else:
            tempo = float(tempo)
        
        # Beat strength from onset envelope
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        beat_strength = float(np.std(onset_env) / (np.mean(onset_env) + 1e-10))
        beat_strength = min(1.0, beat_strength / 2)  # Normalize roughly to 0-1
        
        # Onset density (events per second)
        onsets = librosa.onset.onset_detect(y=y, sr=sr)
        onset_density = len(onsets) / duration if duration > 0 else 0
        
        # === Degradation Indicators ===
        
        # High frequency ratio (energy above 4kHz vs total)
        S = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        high_freq_mask = freqs > 4000
        high_freq_energy = np.sum(S[high_freq_mask, :] ** 2)
        total_energy = np.sum(S ** 2) + 1e-10
        high_freq_ratio = float(high_freq_energy / total_energy)
        
        # Noise floor estimation (10th percentile of power in dB)
        power_db = librosa.amplitude_to_db(S + 1e-10)
        noise_floor = float(np.percentile(power_db, 10))
        
        # Zero crossing rate (can indicate noise/distortion)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        
        # === Harmonic/Chroma Features ===
        
        # Chroma complexity (how many notes are active)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        chroma_complexity = float(np.mean(np.std(chroma, axis=1)))
        
        # Build result
        return AudioFeatures(
            filename=os.path.basename(audio_path),
            duration_seconds=round(duration, 2),
            sample_rate=sr,
            
            spectral_centroid_mean=round(float(np.mean(centroid_normalized)), 4),
            spectral_centroid_std=round(float(np.std(centroid_normalized)), 4),
            spectral_rolloff_mean=round(float(np.mean(rolloff_normalized)), 4),
            spectral_rolloff_std=round(float(np.std(rolloff_normalized)), 4),
            spectral_bandwidth_mean=round(float(np.mean(bandwidth_normalized)), 4),
            spectral_flatness_mean=round(float(np.mean(spectral_flatness)), 4),
            
            rms_mean=round(float(np.mean(rms)), 4),
            rms_std=round(float(np.std(rms)), 4),
            dynamic_range_db=round(dynamic_range, 2),
            
            tempo_bpm=round(tempo, 1),
            beat_strength=round(beat_strength, 4),
            
            high_freq_ratio=round(high_freq_ratio, 4),
            noise_floor_db=round(noise_floor, 2),
            zero_crossing_rate=round(float(np.mean(zcr)), 4),
            
            chroma_complexity=round(chroma_complexity, 4),
            onset_density=round(onset_density, 2),
        )
    
    def analyze_batch(self, audio_paths: List[str]) -> List[AudioFeatures]:
        """Analyze multiple audio files"""
        results = []
        for path in audio_paths:
            try:
                results.append(self.analyze(path))
            except Exception as e:
                print(f"Failed to analyze {path}: {e}")
        return results
    
    def compare(self, features1: AudioFeatures, features2: AudioFeatures) -> Dict[str, Any]:
        """
        Compare two audio files and describe differences.
        Useful for comparing original vs degraded versions.
        """
        d1, d2 = features1.to_dict(), features2.to_dict()
        
        comparison = {
            "file1": features1.filename,
            "file2": features2.filename,
            "differences": {}
        }
        
        # Keys to compare with thresholds for "significant" difference
        compare_keys = {
            "spectral_centroid_mean": 0.05,
            "spectral_rolloff_mean": 0.05,
            "high_freq_ratio": 0.05,
            "spectral_flatness_mean": 0.05,
            "rms_mean": 0.02,
            "dynamic_range_db": 3.0,
            "noise_floor_db": 3.0,
        }
        
        for key, threshold in compare_keys.items():
            diff = d2[key] - d1[key]
            if abs(diff) > threshold:
                comparison["differences"][key] = {
                    "file1": d1[key],
                    "file2": d2[key],
                    "change": round(diff, 4),
                    "percent_change": round(100 * diff / (d1[key] + 1e-10), 1)
                }
        
        return comparison


def get_degradation_profile(features: AudioFeatures) -> Dict[str, Any]:
    """
    Analyze features for Caretaker-style degradation characteristics.
    Returns a profile describing the degradation level and type.
    
    NOTE: This is a basic profile based on signal characteristics.
    For accurate EATEOT stage estimation, use get_caretaker_profile() instead.
    """
    profile = {
        "overall_degradation": "unknown",
        "characteristics": [],
        "estimated_stage": None,  # 1-6 like EATEOT stages
        "scores": {}
    }
    
    # Score different aspects of degradation (0-1, higher = more degraded)
    
    # High frequency loss score
    hf_loss_score = max(0, 1 - (features.high_freq_ratio / 0.4))
    profile["scores"]["high_freq_loss"] = round(hf_loss_score, 2)
    if hf_loss_score > 0.5:
        profile["characteristics"].append("significant high-frequency loss")
    
    # Noise score
    noise_score = min(1, max(0, (features.noise_floor_db + 60) / 40))
    profile["scores"]["noise_level"] = round(noise_score, 2)
    if noise_score > 0.5:
        profile["characteristics"].append("elevated noise floor")
    
    # Dynamic compression score
    compression_score = max(0, 1 - (features.dynamic_range_db / 40))
    profile["scores"]["compression"] = round(compression_score, 2)
    if compression_score > 0.5:
        profile["characteristics"].append("compressed dynamics")
    
    # Tonal degradation (increased flatness = less clear harmonics)
    tonal_degradation = min(1, features.spectral_flatness_mean * 2)
    profile["scores"]["tonal_degradation"] = round(tonal_degradation, 2)
    if tonal_degradation > 0.4:
        profile["characteristics"].append("degraded harmonic clarity")
    
    # Overall degradation score (weighted average)
    overall = (
        hf_loss_score * 0.35 +
        noise_score * 0.25 +
        compression_score * 0.15 +
        tonal_degradation * 0.25
    )
    profile["scores"]["overall"] = round(overall, 2)
    
    # Estimate "stage" (like EATEOT)
    if overall < 0.15:
        profile["overall_degradation"] = "minimal"
        profile["estimated_stage"] = 1
    elif overall < 0.3:
        profile["overall_degradation"] = "light"
        profile["estimated_stage"] = 2
    elif overall < 0.45:
        profile["overall_degradation"] = "moderate"
        profile["estimated_stage"] = 3
    elif overall < 0.6:
        profile["overall_degradation"] = "significant"
        profile["estimated_stage"] = 4
    elif overall < 0.75:
        profile["overall_degradation"] = "heavy"
        profile["estimated_stage"] = 5
    else:
        profile["overall_degradation"] = "extreme"
        profile["estimated_stage"] = 6
    
    return profile


class CaretakerAnalyzer:
    """
    Specialized analyzer for Caretaker-style audio.
    Measures characteristics relevant to memory/cognitive degradation aesthetics
    rather than simple audio quality metrics.
    """
    
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
        self.base_analyzer = AudioAnalyzer(sample_rate)
    
    def analyze(self, audio_path: str) -> Dict[str, Any]:
        """
        Analyze audio for Caretaker-style characteristics.
        
        Returns dict with:
            - basic_features: Standard AudioFeatures
            - caretaker_metrics: Metrics specific to memory-degradation aesthetics
            - estimated_stage: 1-6 EATEOT-style stage estimate
            - stage_reasoning: Explanation of the estimate
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Get basic features
        basic = self.base_analyzer.analyze(audio_path)
        
        # Load audio for advanced analysis
        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        
        # === CARETAKER-SPECIFIC METRICS ===
        
        metrics = {}
        
        # 1. MELODIC CLARITY - Can we detect clear pitch?
        # Use pitch confidence from pyin
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
            sr=sr
        )
        # Higher = clearer melody
        pitch_confidence = float(np.nanmean(voiced_probs)) if voiced_probs is not None else 0.5
        metrics["melodic_clarity"] = round(pitch_confidence, 3)
        
        # 2. ONSET CLARITY - Are note attacks sharp or smeared?
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        # Ratio of peak to mean - higher = sharper attacks
        onset_sharpness = float(np.max(onset_env) / (np.mean(onset_env) + 1e-10))
        onset_sharpness_normalized = min(1.0, onset_sharpness / 10)
        metrics["onset_clarity"] = round(onset_sharpness_normalized, 3)
        
        # 3. SPECTRAL FLUX - How much does the spectrum change?
        # Lower flux = more static/droning (later stages)
        S = np.abs(librosa.stft(y))
        spectral_flux = np.mean(np.diff(S, axis=1) ** 2)
        flux_normalized = min(1.0, spectral_flux / 0.01)
        metrics["spectral_flux"] = round(flux_normalized, 3)
        
        # 4. REVERB ESTIMATION - Longer reverb tails in later stages
        # Use the decay of the autocorrelation
        autocorr = librosa.autocorrelate(y, max_size=sr)  # 1 second max
        autocorr = autocorr / (autocorr[0] + 1e-10)  # Normalize
        # Find where it drops below 0.1
        decay_samples = np.argmax(autocorr < 0.1) if np.any(autocorr < 0.1) else len(autocorr)
        reverb_estimate = decay_samples / sr  # In seconds
        metrics["reverb_density"] = round(min(1.0, reverb_estimate / 0.5), 3)
        
        # 5. HARMONIC STABILITY - Do harmonics stay consistent?
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        # Standard deviation across time - lower = more stable/repetitive
        chroma_stability = 1 - min(1.0, float(np.mean(np.std(chroma, axis=1))) * 5)
        metrics["harmonic_stability"] = round(chroma_stability, 3)
        
        # 6. LOOP DETECTION - Repetition is key to Caretaker aesthetic
        # Use self-similarity matrix
        chroma_stack = librosa.feature.stack_memory(chroma, n_steps=4)
        self_sim = librosa.segment.recurrence_matrix(chroma_stack, mode='affinity', sym=True)
        # High off-diagonal values = repetition
        np.fill_diagonal(self_sim, 0)
        repetition_score = float(np.mean(self_sim))
        metrics["repetition"] = round(min(1.0, repetition_score * 3), 3)
        
        # 7. TEMPORAL COHERENCE - Can we detect phrase structure?
        # Use beat tracking confidence
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        if len(beats) > 1:
            beat_intervals = np.diff(librosa.frames_to_time(beats, sr=sr))
            beat_regularity = 1 - min(1.0, float(np.std(beat_intervals)) * 2)
        else:
            beat_regularity = 0.5
        metrics["temporal_coherence"] = round(beat_regularity, 3)
        
        # === STAGE ESTIMATION ===
        
        # Weights for stage estimation
        # Higher melodic_clarity, onset_clarity, spectral_flux, temporal_coherence = earlier stage
        # Higher reverb_density, harmonic_stability (in a droning way), repetition = later stage
        
        clarity_score = (
            metrics["melodic_clarity"] * 0.3 +
            metrics["onset_clarity"] * 0.25 +
            metrics["spectral_flux"] * 0.2 +
            metrics["temporal_coherence"] * 0.25
        )
        
        dissolution_score = (
            metrics["reverb_density"] * 0.4 +
            (1 - metrics["spectral_flux"]) * 0.3 +  # Static spectrum = later stage
            metrics["repetition"] * 0.3
        )
        
        # Combine: high clarity + low dissolution = early stage
        # low clarity + high dissolution = late stage
        stage_score = (1 - clarity_score) * 0.5 + dissolution_score * 0.5
        
        # Map to 1-6
        if stage_score < 0.2:
            estimated_stage = 1
        elif stage_score < 0.35:
            estimated_stage = 2
        elif stage_score < 0.5:
            estimated_stage = 3
        elif stage_score < 0.65:
            estimated_stage = 4
        elif stage_score < 0.8:
            estimated_stage = 5
        else:
            estimated_stage = 6
        
        # Build reasoning
        reasoning = []
        if metrics["melodic_clarity"] > 0.6:
            reasoning.append("clear melodic content")
        elif metrics["melodic_clarity"] < 0.3:
            reasoning.append("obscured/absent melody")
        
        if metrics["onset_clarity"] > 0.5:
            reasoning.append("defined note attacks")
        elif metrics["onset_clarity"] < 0.2:
            reasoning.append("smeared transients")
        
        if metrics["reverb_density"] > 0.6:
            reasoning.append("heavy reverb/space")
        
        if metrics["spectral_flux"] < 0.3:
            reasoning.append("static/droning texture")
        elif metrics["spectral_flux"] > 0.6:
            reasoning.append("dynamic spectral movement")
        
        if metrics["repetition"] > 0.5:
            reasoning.append("strong loop patterns")
        
        return {
            "filename": os.path.basename(audio_path),
            "basic_features": basic.to_dict(),
            "caretaker_metrics": metrics,
            "scores": {
                "clarity": round(clarity_score, 3),
                "dissolution": round(dissolution_score, 3),
                "stage_score": round(stage_score, 3),
            },
            "estimated_stage": estimated_stage,
            "stage_reasoning": reasoning,
        }
    
    def get_summary(self, analysis: Dict[str, Any]) -> str:
        """Human-readable summary of Caretaker analysis"""
        m = analysis["caretaker_metrics"]
        lines = [
            f"=== Caretaker Analysis: {analysis['filename']} ===",
            "",
            "Clarity Indicators:",
            f"  Melodic clarity:    {self._bar(m['melodic_clarity'])} ({m['melodic_clarity']:.2f})",
            f"  Onset clarity:      {self._bar(m['onset_clarity'])} ({m['onset_clarity']:.2f})",
            f"  Spectral movement:  {self._bar(m['spectral_flux'])} ({m['spectral_flux']:.2f})",
            f"  Temporal coherence: {self._bar(m['temporal_coherence'])} ({m['temporal_coherence']:.2f})",
            "",
            "Dissolution Indicators:",
            f"  Reverb density:     {self._bar(m['reverb_density'])} ({m['reverb_density']:.2f})",
            f"  Harmonic stability: {self._bar(m['harmonic_stability'])} ({m['harmonic_stability']:.2f})",
            f"  Repetition:         {self._bar(m['repetition'])} ({m['repetition']:.2f})",
            "",
            f"Estimated Stage: {analysis['estimated_stage']}/6",
            f"  Clarity score: {analysis['scores']['clarity']:.2f}",
            f"  Dissolution score: {analysis['scores']['dissolution']:.2f}",
            "",
            f"Reasoning: {', '.join(analysis['stage_reasoning']) if analysis['stage_reasoning'] else 'balanced characteristics'}",
        ]
        return "\n".join(lines)
    
    def _bar(self, value: float, width: int = 10) -> str:
        """Create a simple ASCII bar"""
        filled = int(value * width)
        return "█" * filled + "░" * (width - filled)


# === CLI for testing ===

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python audio_analyzer.py <audio_file> [audio_file2 ...]")
        print("       python audio_analyzer.py --caretaker <audio_file>  (use Caretaker-specific analysis)")
        print("\nSupported formats: wav, mp3, flac, ogg, etc.")
        sys.exit(1)
    
    # Check for --caretaker flag
    use_caretaker = "--caretaker" in sys.argv
    audio_files = [f for f in sys.argv[1:] if not f.startswith("--")]
    
    if use_caretaker:
        analyzer = CaretakerAnalyzer()
        for audio_path in audio_files:
            print(f"\n{'='*60}")
            try:
                analysis = analyzer.analyze(audio_path)
                print(analyzer.get_summary(analysis))
                print("\n=== Raw Metrics JSON ===")
                print(json.dumps(analysis["caretaker_metrics"], indent=2))
            except Exception as e:
                print(f"Error analyzing {audio_path}: {e}")
    else:
        analyzer = AudioAnalyzer()
        for audio_path in audio_files:
            print(f"\n{'='*60}")
            print(f"Analyzing: {audio_path}")
            print('='*60)
            
            try:
                features = analyzer.analyze(audio_path)
                print(features.get_summary())
                
                print("\n=== Degradation Profile (Basic) ===")
                profile = get_degradation_profile(features)
                print(f"Overall: {profile['overall_degradation']} (score: {profile['scores']['overall']})")
                print(f"Estimated stage: {profile['estimated_stage']}/6")
                if profile['characteristics']:
                    print(f"Characteristics: {', '.join(profile['characteristics'])}")
                
                print("\n=== Raw JSON ===")
                print(features.to_json())
                
            except Exception as e:
                print(f"Error: {e}")
