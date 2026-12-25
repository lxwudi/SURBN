from __future__ import annotations
import os
import numpy as np
import librosa
import pandas as pd
import re
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch
from whisper_extractor import WhisperExtractor
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift, Shift
from typing import Dict, List, Tuple, Any


def spec_augment(spec, n_time_masks=1, time_mask_param=10, n_freq_masks=1, freq_mask_param=10):
    """对频谱图应用 SpecAugment"""
    spec = spec.clone()
    len_frames = spec.shape[1]
    n_mels = spec.shape[0]

    # 时间掩码
    for _ in range(n_time_masks):
        t = np.random.randint(0, time_mask_param)
        t0 = np.random.randint(0, len_frames - t)
        spec[:, t0:t0 + t] = 0

    # 频率掩码
    for _ in range(n_freq_masks):
        f = np.random.randint(0, freq_mask_param)
        f0 = np.random.randint(0, n_mels - f)
        spec[f0:f0 + f, :] = 0

    return spec

# 允许 librosa 的未来兼容警告静默
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

class AudioDataset(Dataset):
    """语音情感数据集类"""
    
    def __init__(self, features, labels, transform=None):
        self.features = features
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        feature = self.features[idx]
        label = self.labels[idx]
        
        if self.transform:
            feature = self.transform(feature)
            
        return torch.FloatTensor(feature), torch.LongTensor([label]).squeeze()


class AudioSpectrogramDataset(Dataset):
    """用于 CNN/BCNN 的语谱图特征数据集，可选随即增强"""

    def __init__(self, features, labels, augment=False, augment_config=None):
        self.features = features
        self.labels = labels
        self.augment = augment
        default_config = {
            "time_mask_param": 12,
            "freq_mask_param": 8,
            "num_time_masks": 2,
            "num_freq_masks": 2,
            "time_mask_prob": 0.8,
            "freq_mask_prob": 0.8,
            "noise_prob": 0.5,
            "noise_std": 0.02,
            "time_shift_prob": 0.5,
            "max_time_shift": 8,
        }
        if augment_config:
            default_config.update(augment_config)
        self.augment_config = default_config
        # 确保需为整数的增强参数被整型化，防止 torch.randint 类型错误
        for k in ("time_mask_param", "freq_mask_param", "num_time_masks", "num_freq_masks", "max_time_shift"):
            v = self.augment_config.get(k, 0)
            try:
                v_int = int(v)
            except Exception:
                try:
                    v_int = int(float(v))
                except Exception:
                    v_int = 0
            if v_int < 0:
                v_int = 0
            self.augment_config[k] = v_int

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = torch.FloatTensor(self.features[idx])
        label = self.labels[idx]

        if self.augment:
            feature = self._apply_augment(feature)

        return feature, torch.LongTensor([label]).squeeze()


class AudioFileDataset(Dataset):
    """从文件路径加载音频并动态提取特征的数据集"""

    def __init__(self, file_paths, labels, feature_extractor, augment=False):
        self.file_paths = file_paths
        self.labels = labels
        self.feature_extractor = feature_extractor
        self.augment = augment

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]

        # 特征提取器现在应处理增强
        feature = self.feature_extractor(file_path, augment=self.augment)
        if feature is None:
            # 如果特征提取失败，则返回一个虚拟的零张量和标签
            # DataLoader 的 collate_fn 应该能够处理这个问题，或者我们可以过滤掉这些样本
            # 在这里，我们返回一个可识别的错误信号，以便在 collate_fn 中处理
            return None, None

        # 如果 feature 是 (spec, global_whisper_vector) 的 tuple，则返回对应的张量对
        if isinstance(feature, (list, tuple)) and len(feature) == 2:
            spec_feat, whisper_vec = feature
            return (torch.FloatTensor(spec_feat), torch.FloatTensor(whisper_vec)), torch.LongTensor([label]).squeeze()

        return torch.FloatTensor(feature), torch.LongTensor([label]).squeeze()


class DataProcessor:
    """数据处理器类"""
    
    def __init__(self, config: Dict, sample_rate=16000, n_mfcc=13, n_fft=2048, hop_length=512):
        self.config = config
        self.dataset_name = str(self.config.get("dataset", "")).lower()
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.label_encoder = LabelEncoder()
        # CNN 特征相关参数
        self.n_mels = 64
        self.max_frames = 128
        self.cnn_feature_cache = {}
        self.whisper_feature_cache = {}
        # 数据集专属 PCA 映射：按顶层数据集目录（如 EMODB/SAVEE）缓存已加载的 PCA
        self.whisper_pca_map = {}
        # 是否将 Whisper 特征作为全局向量（不进行按时间 tile），默认为 True（推荐）
        self.whisper_use_global = bool(self.config.get('whisper_use_global', True))
        # 延迟加载 WhisperExtractor：如果存在磁盘缓存，则不自动加载大模型以节省显存
        self.whisper_model_name = self.config.get('whisper_model', 'large-v3')
        self.whisper_cache_root = self.config.get('whisper_cache')  # e.g. 'whisper_models/cache_large'
        self.whisper_pooling = self.config.get('whisper_pooling', 'mean')
        self.whisper_extractor = None
        # 是否在控制台打印 Whisper 缓存/加载的成功信息（默认为 False，减少终端输出）
        self.whisper_verbose = bool(self.config.get('whisper_verbose', False))

        # 定义音频增强管道
        self.audio_augment_pipeline = Compose([
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
            TimeStretch(min_rate=0.8, max_rate=1.25, p=0.5),
            PitchShift(min_semitones=-4, max_semitones=4, p=0.5),
            Shift(min_shift=-0.5, max_shift=0.5, p=0.5),
        ])

    def _apply_audio_augmentations(self, y: np.ndarray) -> np.ndarray:
        """应用音频数据增强"""
        return self.audio_augment_pipeline(samples=y, sample_rate=self.sample_rate)

    def _get_log_mel_spectrogram(self, audio_path, augment=False):
        """从音频文件提取对数梅尔频谱图，可选增强"""
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)

            if augment:
                audio = self._apply_audio_augmentations(audio)

            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                power=2.0
            )
            log_mel = librosa.power_to_db(mel + 1e-10)
            log_mel = log_mel[:, :self.max_frames]

            if augment:
                log_mel = spec_augment(torch.from_numpy(log_mel)).numpy()

            return log_mel
        except Exception as e:
            print(f"Error processing {audio_path} for log-mel spectrogram: {e}")
            return None

    def extract_whisper_features(self, audio_path, force_recompute=False):
        """
        优先从磁盘缓存加载预计算的 Whisper 特征（.npy），如果找不到再使用 `WhisperExtractor` 在线计算并可选地缓存。

        缓存路径约定（相对于 data_root）：
            <whisper_cache>/<relative_path_from_data_root>.npy
        例如: data/EMODB/anger/03a02Wc.wav -> whisper_models/cache_large/EMODB/anger/03a02Wc.npy
        """
        dataset_root_names = {"emodb", "savee", "iemocap", "casia", "EMODB", "SAVEE", "IEMOCAP", "CASIA"}

        def _canonical_dataset_root() -> str | None:
            m = {
                "emodb": "EMODB",
                "savee": "SAVEE",
                "iemocap": "IEMOCAP",
                "casia": "CASIA",
            }
            return m.get(self.dataset_name)

        def _normalize_cache_relpath(rel_path: str) -> tuple[str, str | None]:
            rel_path = str(rel_path).lstrip("\\/") if rel_path is not None else ""
            head = rel_path.split(os.sep)[0] if rel_path else ""
            if head in dataset_root_names:
                return rel_path, head
            canon = _canonical_dataset_root()
            if canon:
                return os.path.join(canon, rel_path), canon
            return rel_path, (head if head else None)

        data_root = self.config.get("data_root", "data")
        try:
            rel_path_for_ds = os.path.relpath(audio_path, start=data_root)
        except Exception:
            rel_path_for_ds = os.path.basename(audio_path)
        cache_rel_path, dataset_name = _normalize_cache_relpath(rel_path_for_ds)
        
        def _get_pca_for_dataset(ds_name):
            # Only fold-scoped PCA injected by the current training/evaluation flow is allowed.
            if ds_name:
                key = str(ds_name)
                if key in self.whisper_pca_map:
                    return self.whisper_pca_map[key]
            return None

        def _apply_fold_pca(raw_features):
            pca = _get_pca_for_dataset(dataset_name)
            if pca is None:
                return raw_features
            expected = int(pca.n_features_in_)
            if raw_features.shape != (expected,):
                raise ValueError(
                    f"Expected raw Whisper features with dimension {expected} for '{audio_path}', "
                    f"got {raw_features.shape}. Recompute the raw cache with the same model and pooling; "
                    "fold-specific PCA outputs cannot be reused across folds."
                )
            return pca.transform(raw_features.reshape(1, -1))[0]

        # 内存缓存检查
        if not force_recompute and audio_path in self.whisper_feature_cache:
            cached_feat = self.whisper_feature_cache[audio_path]
            # 额外检查：如果缓存的特征维度不匹配期望的维度，强制重新计算
            pca_for_ds = _get_pca_for_dataset(dataset_name)
            expected_dim = int(getattr(pca_for_ds, 'n_components_', 0)) if pca_for_ds is not None else self.get_whisper_feature_dim()
            if expected_dim > 0 and len(cached_feat) != expected_dim:
                print(f"Warning: cached Whisper feature dimension {len(cached_feat)} doesn't match expected {expected_dim}, recomputing...")
                force_recompute = True
            else:
                return cached_feat

        # 优先从磁盘缓存读取
        whisper_cache_root = self.config.get('whisper_cache')
        alt_cache_rel_path = None
        if whisper_cache_root:
            try:
                rel_path = cache_rel_path
            except Exception:
                rel_path = os.path.basename(audio_path)
            feature_path = os.path.join(whisper_cache_root, os.path.splitext(rel_path)[0] + '.npy')
            if dataset_name:
                try:
                    ds = str(dataset_name)
                    norm_rel = os.path.normpath(rel_path)
                    parts = norm_rel.split(os.sep)
                    if not (len(parts) >= 2 and parts[0].lower() == ds.lower() and parts[1].lower() == ds.lower()):
                        double_dir = os.path.join(whisper_cache_root, ds, ds)
                        if os.path.isdir(double_dir):
                            alt_cache_rel_path = os.path.join(ds, rel_path)
                except Exception:
                    alt_cache_rel_path = None
            
            legacy_feature_path = None
            try:
                legacy_rel = os.path.relpath(audio_path, start=data_root)
                legacy_feature_path = os.path.join(whisper_cache_root, os.path.splitext(legacy_rel)[0] + '.npy')
            except Exception:
                legacy_feature_path = None

            alt_feature_path = None
            if alt_cache_rel_path:
                alt_feature_path = os.path.join(whisper_cache_root, os.path.splitext(alt_cache_rel_path)[0] + '.npy')

            chosen_path = feature_path
            if (not os.path.exists(chosen_path)) and alt_feature_path and os.path.exists(alt_feature_path):
                chosen_path = alt_feature_path
            if (not os.path.exists(chosen_path)) and legacy_feature_path and os.path.exists(legacy_feature_path):
                chosen_path = legacy_feature_path

            if os.path.exists(chosen_path) and not force_recompute:
                try:
                    feats = np.load(chosen_path)
                    feats = np.array(feats).reshape(-1)
                except Exception as e:
                    print(f"无法加载缓存的Whisper特征 {chosen_path}: {e}")
                else:
                    feats = _apply_fold_pca(feats)
                    self.whisper_feature_cache[audio_path] = feats
                    return feats

        # 回退到在线提取（如果缓存缺失，则延迟加载 WhisperExtractor）
        if self.whisper_extractor is None:
            try:
                if self.whisper_verbose:
                    print(f"加载 Whisper 模型用于在线特征提取: {self.whisper_model_name}")
                # 传递 pooling 配置以确保在线提取维度与预期一致（如与 PCA 输入对齐）
                self.whisper_extractor = WhisperExtractor(
                    model_name=self.whisper_model_name,
                    pooling=self.whisper_pooling,
                )
            except Exception as e:
                print(f"无法加载 Whisper 模型: {e}")
                return None

        features = self.whisper_extractor.extract_features(audio_path)
        if features is None:
            return None
        raw_features = np.array(features).reshape(-1)
        features = _apply_fold_pca(raw_features)

        # 将在线提取结果写入磁盘缓存（如果 whisper_cache_root 配置存在）
        if whisper_cache_root and features is not None:
            try:
                save_rel = cache_rel_path
                if alt_cache_rel_path:
                    alt_out = os.path.join(whisper_cache_root, os.path.splitext(alt_cache_rel_path)[0] + '.npy')
                    alt_dir = os.path.dirname(alt_out)
                    if os.path.exists(alt_dir) or os.path.exists(alt_out):
                        save_rel = alt_cache_rel_path
                out_path = os.path.join(whisper_cache_root, os.path.splitext(save_rel)[0] + '.npy')
                out_dir = os.path.dirname(out_path)
                os.makedirs(out_dir, exist_ok=True)
                # Shared disk caches contain only raw, fold-independent embeddings.
                np.save(out_path, raw_features)
                if self.whisper_verbose:
                    print(f"Saved Whisper features to cache: {out_path}")
            except Exception as e:
                print(f"无法保存Whisper特征到 {out_path}: {e}")

        self.whisper_feature_cache[audio_path] = features
        return features
        
    def extract_features(self, audio_path, max_length=None):
        """
        提取音频特征
        
        Args:
            audio_path: 音频文件路径
            max_length: 最大长度（秒）
            
        Returns:
            features: 提取的特征向量
        """
        try:
            # 加载音频文件
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # 如果指定了最大长度，进行截断或填充
            if max_length:
                max_samples = int(max_length * self.sample_rate)
                if len(audio) > max_samples:
                    audio = audio[:max_samples]
                else:
                    audio = np.pad(audio, (0, max_samples - len(audio)), 'constant')
            
            # 提取MFCC特征
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc, 
                                      n_fft=self.n_fft, hop_length=self.hop_length)
            
            # 提取谱质心
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, 
                                                                hop_length=self.hop_length)
            
            # 提取谱带宽
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr, 
                                                                  hop_length=self.hop_length)
            
            # 提取谱滚降
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, 
                                                              hop_length=self.hop_length)
            
            # 提取零交叉率
            zcr = librosa.feature.zero_crossing_rate(audio, hop_length=self.hop_length)
            
            # 提取色度特征
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=self.hop_length)
            
            # 提取梅尔频谱
            mel_spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, 
                                                           hop_length=self.hop_length)
            
            # 合并所有特征
            features = np.vstack([
                mfcc,
                spectral_centroid,
                spectral_bandwidth,
                spectral_rolloff,
                zcr,
                chroma,
                mel_spectrogram
            ])
            
            # 计算统计特征（均值和标准差）
            features_mean = np.mean(features, axis=1)
            features_std = np.std(features, axis=1)
            
            # 合并统计特征
            combined_features = np.concatenate([features_mean, features_std])
            
            return combined_features
            
        except Exception as e:
            print(f"处理音频文件 {audio_path} 时出错: {e}")
            return None



    def extract_cnn_features(self, audio_path, use_whisper, augment=False, force_recompute=False):
        cache_key = f"{audio_path}_{use_whisper}_{augment}"
        if not force_recompute and cache_key in self.cnn_feature_cache:
            return self.cnn_feature_cache[cache_key]

        log_mel = self._get_log_mel_spectrogram(audio_path, augment=augment)
        if log_mel is None:
            return None

        if use_whisper:
            whisper_features = self.extract_whisper_features(audio_path, force_recompute)
            if whisper_features is not None and len(whisper_features) > 0:
                # 如果配置要求使用全局向量（不 tile），则返回一个 (spec, global_vector) 的 tuple
                if self.whisper_use_global:
                    # 确保 whisper_features 为 1D 向量
                    wf = np.array(whisper_features).reshape(-1)
                    feature_tuple = (log_mel, wf)
                    # 先做标准化/填充等 -> 归一化后再返回
                    log_mel_local = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)

                    if log_mel_local.shape[1] < self.max_frames:
                        pad_width = self.max_frames - log_mel_local.shape[1]
                        log_mel_local = np.pad(log_mel_local, ((0, 0), (0, pad_width)), mode="constant")
                    else:
                        log_mel_local = log_mel_local[:, :self.max_frames]

                    feature = np.expand_dims(log_mel_local, axis=0)
                    # 存储为 tuple (spec_feature, global_whisper_vector)
                    self.cnn_feature_cache[cache_key] = (feature, wf)
                    return (feature, wf)
                else:
                    whisper_features_tiled = np.tile(whisper_features[:, np.newaxis], (1, log_mel.shape[1]))
                    log_mel = np.vstack((log_mel, whisper_features_tiled))
            else:
                # 如果Whisper特征提取失败，跳过此样本以保持输入通道一致性
                return None
        # 若未在全局模式下已处理，则继续处理合并后的 log_mel
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)

        if log_mel.shape[1] < self.max_frames:
            pad_width = self.max_frames - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode="constant")
        else:
            log_mel = log_mel[:, :self.max_frames]

        feature = np.expand_dims(log_mel, axis=0)
        self.cnn_feature_cache[cache_key] = feature
        return feature

    def extract_mfcc_zcr_frames(self, audio_path, force_recompute=False, max_frames: int = 130, n_mfcc: int = 20):
        """提取MFCC(20)+ZCR(1)的逐帧特征，形成 1×21×max_frames 的输入。

        - 统一音频到 max_frames*hop_length 样本数
        - 帧维标准化为零均值单位方差（逐样本）
        - 若帧数不足，做边缘填充；超出则截断
        """
        cache_key = (audio_path, "mfcc_zcr", max_frames, n_mfcc)
        if not force_recompute and cache_key in self.cnn_feature_cache:
            return self.cnn_feature_cache[cache_key]

        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            # 统一长度：截断或零填充至 max_frames 对应的样本数
            target_length = max_frames * self.hop_length
            if len(audio) > target_length:
                audio = audio[:target_length]
            elif len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)), mode="constant")

            # 计算逐帧特征
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=self.n_fft, hop_length=self.hop_length)
            zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=self.hop_length)

            # 对齐帧数并拼接: 21 × T
            T = max(mfcc.shape[1], zcr.shape[1])
            if mfcc.shape[1] < T:
                mfcc = librosa.util.fix_length(mfcc, size=T, axis=1)
            if zcr.shape[1] < T:
                zcr = librosa.util.fix_length(zcr, size=T, axis=1)
            feats = np.vstack([mfcc, zcr])  # [21, T]

            # 标准化到零均值单位方差（逐样本）
            feats = (feats - feats.mean()) / (feats.std() + 1e-6)

            # 统一到 max_frames
            if feats.shape[1] < max_frames:
                pad_width = max_frames - feats.shape[1]
                feats = np.pad(feats, ((0, 0), (0, pad_width)), mode="edge")
            else:
                feats = feats[:, :max_frames]

            feature = np.expand_dims(feats, axis=0)  # 1×21×max_frames
            self.cnn_feature_cache[cache_key] = feature
            return feature
        except Exception as e:
            print(f"处理音频文件 {audio_path} 时出错: {e}")
            return None

    def get_whisper_feature_dim(self) -> int:
        """尝试检测 Whisper/缓存特征的维度。

        返回整数维度；如果无法检测则返回 0。
        注意：本函数不修改任何实例状态（使用局部变量加载 PCA），
        以避免在 CV 折间调用时污染折内 PCA 设置。
        """
        try:
            # 优先使用已记录的折内 PCA（whisper_pca_map 中非 None 的条目）
            active_pca = None
            for v in self.whisper_pca_map.values():
                if v is not None:
                    active_pca = v
                    break

            if self.whisper_cache_root:
                # 尝试找第一个 .npy 文件以检测原始特征维度
                for root, _, files in os.walk(self.whisper_cache_root):
                    for fn in files:
                        if fn.lower().endswith('.npy'):
                            try:
                                arr = np.load(os.path.join(root, fn))
                                if arr is None:
                                    continue
                                arr = np.array(arr).reshape(-1)
                                dim = int(arr.shape[0])
                                if active_pca is not None:
                                    try:
                                        if dim == int(getattr(active_pca, 'n_features_in_', dim)):
                                            return int(getattr(active_pca, 'n_components_', 128))
                                        if dim == int(getattr(active_pca, 'n_components_', dim)):
                                            return dim
                                    except Exception:
                                        pass
                                return dim
                            except Exception:
                                continue
                if active_pca is not None:
                    try:
                        return int(getattr(active_pca, 'n_components_', 128))
                    except Exception:
                        return 128

            # 根据模型与池化方式给出合理默认值
            base_dim = 1280 if ("large" in str(self.whisper_model_name)) else 768
            if str(self.whisper_pooling).lower() == 'mean_std':
                return int(base_dim * 2)
            else:
                return int(base_dim)
        except Exception:
            pass
        return 0
    
    def load_emodb_dataset(self, data_path):
        """
        加载EMODB数据集
        
        Args:
            data_path: EMODB数据集路径
            
        Returns:
            features: 特征数组
            labels: 标签数组
            emotion_mapping: 情感映射字典
        """
        emotion_mapping = {
            'anger': 0,
            'boredom': 1,
            'disgust': 2,
            'fear': 3,
            'happiness': 4,
            'neutral': 5,
            'sadness': 6
        }
        
        features = []
        labels = []
        
        for emotion, label in emotion_mapping.items():
            emotion_path = os.path.join(data_path, emotion)
            if os.path.exists(emotion_path):
                for file in sorted(os.listdir(emotion_path)):
                    if file.endswith('.wav'):
                        file_path = os.path.join(emotion_path, file)
                        feature = self.extract_features(file_path, max_length=3.0)
                        if feature is not None:
                            features.append(feature)
                            labels.append(label)
        
        return np.array(features), np.array(labels), emotion_mapping

    def load_emodb_dataset_cnn(self, data_path, feature_type: str = "logmel", use_whisper: bool = False):
        features = []
        labels = []
        file_paths = []
        emotion_mapping = {
            'anger': 0,
            'boredom': 1,
            'disgust': 2,
            'fear': 3,
            'happiness': 4,
            'neutral': 5,
            'sadness': 6
        }

        for emotion, label in emotion_mapping.items():
            emotion_path = os.path.join(data_path, emotion)
            if os.path.exists(emotion_path):
                for file in sorted(os.listdir(emotion_path)):
                    if file.endswith('.wav'):
                        file_path = os.path.join(emotion_path, file)
                        if feature_type == "path":
                            # 当使用路径加载时，我们先不提取特征，但要确保文件存在
                            if os.path.exists(file_path):
                                features.append(None)
                                labels.append(label)
                                file_paths.append(file_path)
                            continue
                        if feature_type == "mfcc_zcr":
                            feature = self.extract_mfcc_zcr_frames(file_path)
                        elif feature_type == "logmel_deltas":
                            base = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                            if base is not None:
                                logmel = base[0]
                                delta1 = librosa.feature.delta(logmel, order=1)
                                delta2 = librosa.feature.delta(logmel, order=2)
                                stacked = np.stack([logmel, delta1, delta2], axis=0)
                                stacked = (stacked - stacked.mean()) / (stacked.std() + 1e-6)
                                feature = stacked
                            else:
                                feature = None
                        else:
                            feature = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                        if feature is not None:
                            features.append(feature)
                            labels.append(label)
                            file_paths.append(file_path)

        return np.array(features), np.array(labels), emotion_mapping, np.array(file_paths)
    
    def load_savee_dataset(self, data_path):
        """
        加载SAVEE数据集
        
        Args:
            data_path: SAVEE数据集路径
            
        Returns:
            features: 特征数组
            labels: 标签数组
            emotion_mapping: 情感映射字典
        """
        emotion_mapping = {
            'anger': 0,
            'disgust': 1,
            'fear': 2,
            'happiness': 3,
            'neutral': 4,
            'sadness': 5,
            'surprise': 6
        }
        
        features = []
        labels = []
        
        for emotion, label in emotion_mapping.items():
            emotion_path = os.path.join(data_path, emotion)
            if os.path.exists(emotion_path):
                for file in sorted(os.listdir(emotion_path)):
                    if file.endswith('.wav'):
                        file_path = os.path.join(emotion_path, file)
                        feature = self.extract_features(file_path, max_length=3.0)
                        if feature is not None:
                            features.append(feature)
                            labels.append(label)
        
        return np.array(features), np.array(labels), emotion_mapping

    def load_savee_dataset_cnn(self, data_path, feature_type: str = "logmel", use_whisper: bool = False):
        features = []
        labels = []
        file_paths = []
        emotion_mapping = {
            'anger': 0,
            'disgust': 1,
            'fear': 2,
            'happiness': 3,
            'neutral': 4,
            'sadness': 5,
            'surprise': 6
        }

        for emotion, label in emotion_mapping.items():
            emotion_path = os.path.join(data_path, emotion)
            if os.path.exists(emotion_path):
                for file in sorted(os.listdir(emotion_path)):
                    if file.endswith('.wav'):
                        file_path = os.path.join(emotion_path, file)
                        if feature_type == "path":
                            if os.path.exists(file_path):
                                features.append(None)
                                labels.append(label)
                                file_paths.append(file_path)
                            continue
                        if feature_type == "mfcc_zcr":
                            feature = self.extract_mfcc_zcr_frames(file_path)
                        elif feature_type == "logmel_deltas":
                            base = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                            if base is not None:
                                logmel = base[0]
                                delta1 = librosa.feature.delta(logmel, order=1)
                                delta2 = librosa.feature.delta(logmel, order=2)
                                stacked = np.stack([logmel, delta1, delta2], axis=0)
                                stacked = (stacked - stacked.mean()) / (stacked.std() + 1e-6)
                                feature = stacked
                            else:
                                feature = None
                        else:
                            feature = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                        if feature is not None:
                            features.append(feature)
                            labels.append(label)
                            file_paths.append(file_path)

        return np.array(features), np.array(labels), emotion_mapping, np.array(file_paths)

    def load_iemocap_dataset_cnn(self, data_path, feature_type: str = "logmel", use_whisper: bool = False):
        """加载 IEMOCAP 的四分类数据（anger/happiness/neutral/sadness）用于 CNN/BCNN。

        当 feature_type == "path" 时，仅返回文件路径与标签，延迟到 Dataset 在线提取特征。
        """
        features = []
        labels = []
        file_paths = []
        emotion_mapping = {
            'anger': 0,
            'happiness': 1,
            'neutral': 2,
            'sadness': 3,
        }

        for emotion, label in emotion_mapping.items():
            emotion_path = os.path.join(data_path, emotion)
            if os.path.exists(emotion_path):
                for file in sorted(os.listdir(emotion_path)):
                    if file.endswith('.wav'):
                        file_path = os.path.join(emotion_path, file)
                        if feature_type == "path":
                            if os.path.exists(file_path):
                                features.append(None)
                                labels.append(label)
                                file_paths.append(file_path)
                            continue
                        if feature_type == "mfcc_zcr":
                            feature = self.extract_mfcc_zcr_frames(file_path)
                        elif feature_type == "logmel_deltas":
                            base = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                            if base is not None:
                                logmel = base[0]
                                delta1 = librosa.feature.delta(logmel, order=1)
                                delta2 = librosa.feature.delta(logmel, order=2)
                                stacked = np.stack([logmel, delta1, delta2], axis=0)
                                stacked = (stacked - stacked.mean()) / (stacked.std() + 1e-6)
                                feature = stacked
                            else:
                                feature = None
                        else:
                            feature = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                        if feature is not None:
                            features.append(feature)
                            labels.append(label)
                            file_paths.append(file_path)

        return np.array(features), np.array(labels), emotion_mapping, np.array(file_paths)

    def load_casia_dataset_cnn(self, data_path, feature_type: str = "logmel", use_whisper: bool = False):
        """加载 CASIA 的六分类数据（anger/fear/happiness/neutral/sadness/surprise）用于 CNN/BCNN。

        支持递归扫描 `data_path` 下的变体目录（如 CASIA1200/CASIA300/liu/...）。
        目录名同义词：
          - anger: {anger, angry}
          - fear: {fear, fearful}
          - happiness: {happiness, happy}
          - neutral: {neutral}
          - sadness: {sadness, sad}
          - surprise: {surprise, surprised}
        当 feature_type == "path" 时，仅返回文件路径与标签。
        """
        features = []
        labels = []
        file_paths = []
        emotion_mapping = {
            'anger': 0,
            'fear': 1,
            'happiness': 2,
            'neutral': 3,
            'sadness': 4,
            'surprise': 5,
        }
        synonyms = {
            'anger': {"anger", "angry"},
            'fear': {"fear", "fearful"},
            'happiness': {"happiness", "happy"},
            'neutral': {"neutral"},
            'sadness': {"sadness", "sad"},
            'surprise': {"surprise", "surprised"},
        }

        for root, dirs, files in os.walk(data_path):
            base = os.path.basename(root).lower()
            target_emotion = None
            for emo, names in synonyms.items():
                if base in names:
                    target_emotion = emo
                    break
            if target_emotion is None:
                continue
            label = emotion_mapping[target_emotion]
            for file in sorted(files):
                if file.endswith('.wav'):
                    file_path = os.path.join(root, file)
                    if feature_type == "path":
                        if os.path.exists(file_path):
                            features.append(None)
                            labels.append(label)
                            file_paths.append(file_path)
                        continue
                    if feature_type == "mfcc_zcr":
                        feature = self.extract_mfcc_zcr_frames(file_path)
                    elif feature_type == "logmel_deltas":
                        base = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                        if base is not None:
                            logmel = base[0]
                            delta1 = librosa.feature.delta(logmel, order=1)
                            delta2 = librosa.feature.delta(logmel, order=2)
                            stacked = np.stack([logmel, delta1, delta2], axis=0)
                            stacked = (stacked - stacked.mean()) / (stacked.std() + 1e-6)
                            feature = stacked
                        else:
                            feature = None
                    else:
                        feature = self.extract_cnn_features(file_path, use_whisper=use_whisper)
                    if feature is not None:
                        features.append(feature)
                        labels.append(label)
                        file_paths.append(file_path)

        return np.array(features), np.array(labels), emotion_mapping, np.array(file_paths)

    def prepare_cnn_data(
        self,
        dataset_name,
        data_path,
        val_size=0.2,
        random_state=42,
        batch_size=16,
        augment=True,
        augment_config=None,
        balanced_sampling=True,
        feature_type: str = "logmel",
        use_whisper: bool = False,
        test_augment: bool = False,
        test_augment_config: dict | None = None,
        split_indices: dict | None = None,
        use_audio_augmentation: bool = False,  # 新增参数
        label_noise_rate: float = 0.0,
        label_noise_seed: int | None = None,
    ):
        """为 CNN/BCNN 准备特征数据（样本级分层划分；支持固定划分索引）"""
        ds_name = dataset_name.lower()
        if ds_name == 'emodb':
            # 注意：这里我们只加载文件路径和标签，而不是完整的特征
            _, labels, emotion_mapping, file_paths = self.load_emodb_dataset_cnn(data_path, feature_type="path", use_whisper=use_whisper)
        elif ds_name == 'savee':
            _, labels, emotion_mapping, file_paths = self.load_savee_dataset_cnn(data_path, feature_type="path", use_whisper=use_whisper)
        elif ds_name == 'iemocap':
            _, labels, emotion_mapping, file_paths = self.load_iemocap_dataset_cnn(data_path, feature_type="path", use_whisper=use_whisper)
        elif ds_name == 'casia':
            _, labels, emotion_mapping, file_paths = self.load_casia_dataset_cnn(data_path, feature_type="path", use_whisper=use_whisper)
        elif ds_name in {'joint', 'joint_emodb_savee', 'multi_common6'}:
            # 联合数据集：EMODB+SAVEE，统一到公共6类（anger, disgust, fear, happiness, neutral, sadness）
            # - EMODB 的 boredom → neutral
            # - SAVEE 的 surprise → 丢弃
            emodb_dir = os.path.join(data_path, 'EMODB')
            savee_dir = os.path.join(data_path, 'SAVEE')
            if not (os.path.isdir(emodb_dir) and os.path.isdir(savee_dir)):
                raise FileNotFoundError(f"联合数据集要求存在子目录: {emodb_dir} 与 {savee_dir}")

            _, labels_e, map_e, paths_e = self.load_emodb_dataset_cnn(emodb_dir, feature_type="path", use_whisper=use_whisper)
            _, labels_s, map_s, paths_s = self.load_savee_dataset_cnn(savee_dir, feature_type="path", use_whisper=use_whisper)

            inv_e = {v: k for k, v in map_e.items()}
            inv_s = {v: k for k, v in map_s.items()}
            common_mapping = {
                'anger': 0,
                'disgust': 1,
                'fear': 2,
                'happiness': 3,
                'neutral': 4,
                'sadness': 5,
            }

            # 映射 EMODB 标签到公共6类（boredom 合并到 neutral）
            mapped_labels_e = []
            kept_paths_e = []
            for li, fp in zip(labels_e, paths_e):
                name = inv_e.get(int(li), None)
                if name is None:
                    continue
                if name == 'boredom':
                    name = 'neutral'
                common_id = common_mapping.get(name, None)
                if common_id is None:
                    continue
                mapped_labels_e.append(common_id)
                kept_paths_e.append(fp)

            # 映射 SAVEE 标签到公共6类（丢弃 surprise）
            mapped_labels_s = []
            kept_paths_s = []
            for li, fp in zip(labels_s, paths_s):
                name = inv_s.get(int(li), None)
                if name is None or name == 'surprise':
                    continue
                common_id = common_mapping.get(name, None)
                if common_id is None:
                    continue
                mapped_labels_s.append(common_id)
                kept_paths_s.append(fp)

            # 合并
            file_paths = np.array(kept_paths_e + kept_paths_s)
            labels = np.array(mapped_labels_e + mapped_labels_s, dtype=int)
            emotion_mapping = common_mapping
        elif ds_name == 'iemocap':
            _, labels, emotion_mapping, file_paths = self.load_iemocap_dataset_cnn(data_path, feature_type="path", use_whisper=use_whisper)
        elif ds_name == 'casia':
            _, labels, emotion_mapping, file_paths = self.load_casia_dataset_cnn(data_path, feature_type="path", use_whisper=use_whisper)
        else:
            raise ValueError("不支持的数据集名称。请使用 'emodb'、'savee'、'joint'、'iemocap' 或 'casia'")

        # 根据提供的固定索引或随机划分生成训练/验证/测试集合
        n_samples = len(labels)
        indices = np.arange(n_samples)
        if split_indices is not None:
            train_indices = split_indices.get('train', [])
            val_indices = split_indices.get('val', [])
            split_indices_out = split_indices
        else:
            # 创建说话人无关的划分
            speaker_ids = [os.path.basename(p).split('_')[0] for p in file_paths]
            gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
            train_indices, val_indices = next(gss.split(file_paths, labels, groups=speaker_ids))

            split_indices_out = {
                'train': train_indices.tolist(),
                'val': val_indices.tolist(),
            }

        X_train_paths, y_train = file_paths[train_indices], labels[train_indices]
        X_val_paths, y_val = file_paths[val_indices], labels[val_indices]
        y_train_clean = np.asarray(y_train, dtype=int).copy()
        label_noise_info = {
            "rate": float(label_noise_rate or 0.0),
            "seed": None if label_noise_seed is None else int(label_noise_seed),
            "num_corrupted": 0,
            "num_train": int(len(y_train_clean)),
            "corrupted_indices_within_train": [],
        }
        if label_noise_rate and float(label_noise_rate) > 0:
            rate = min(max(float(label_noise_rate), 0.0), 1.0)
            rng = np.random.default_rng(label_noise_seed)
            y_train = y_train_clean.copy()
            all_classes = np.array(sorted(np.unique(labels)), dtype=int)
            corrupt_mask = rng.random(len(y_train)) < rate
            corrupt_positions = np.flatnonzero(corrupt_mask)
            for pos in corrupt_positions:
                candidates = all_classes[all_classes != int(y_train[pos])]
                if len(candidates) > 0:
                    y_train[pos] = int(rng.choice(candidates))
            label_noise_info.update(
                {
                    "rate": rate,
                    "num_corrupted": int(len(corrupt_positions)),
                    "corrupted_indices_within_train": [int(x) for x in corrupt_positions.tolist()],
                }
            )

        # 创建数据集实例
        # 训练集：启用音频增强
        train_dataset = AudioFileDataset(
            X_train_paths, y_train, 
            feature_extractor=lambda path, augment: self.extract_cnn_features(path, use_whisper, augment=augment),
            augment=use_audio_augmentation
        )
        # 验证集：禁用增强
        val_dataset = AudioFileDataset(
            X_val_paths, y_val, 
            feature_extractor=lambda path, augment: self.extract_cnn_features(path, use_whisper, augment=False),
            augment=False
        )
        def collate_fn(batch):
            # 过滤掉特征提取失败的样本
            batch = [b for b in batch if b[0] is not None]
            if not batch:
                return torch.empty(0), torch.empty(0)
            return torch.utils.data.dataloader.default_collate(batch)

        if balanced_sampling:
            class_counts = np.bincount(y_train, minlength=len(np.unique(labels)))
            class_weights = 1.0 / (class_counts + 1e-6)
            sample_weights = class_weights[y_train]
            sampler = WeightedRandomSampler(
                weights=torch.from_numpy(sample_weights).double(),
                num_samples=len(sample_weights),
                replacement=True,
            )
            train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, drop_last=False, collate_fn=collate_fn)
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=len(y_train) > batch_size,
                collate_fn=collate_fn
            )

        loaders = {
            'train': train_loader,
        }
        if val_dataset is not None:
            loaders['val'] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        # 对于特征形状，我们需要从一个样本中获取它
        # 注意：这假设所有特征具有相同的形状
        sample_feature = None
        for i in range(len(train_dataset)):
            sample_feature, _ = train_dataset[i]
            if sample_feature is not None:
                break
        if sample_feature is None:
            raise ValueError("无法获取有效的特征样本，所有样本的特征提取都失败了")

        # 如果 sample_feature 是 (spec, global_whisper) 的 tuple，则仅用 spec（CNN 输入）推断形状
        if isinstance(sample_feature, (list, tuple)) and len(sample_feature) >= 1:
            spec_sample = sample_feature[0]
        else:
            spec_sample = sample_feature

        feature_shape = spec_sample.shape
        num_classes = len(np.unique(labels))

        # 标准化信息现在是象征性的，因为我们是在线的
        return loaders, feature_shape, num_classes, emotion_mapping, {
            'mean': 0,
            'std': 1,
            'split_indices': split_indices_out,
            'label_noise': label_noise_info,
        }



