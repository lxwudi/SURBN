import torch
import whisper
import numpy as np
from typing import Optional


def _stat_pool(x: torch.Tensor) -> torch.Tensor:
    """
    Apply simple statistics pooling over time: concatenate mean and std.
    Expect x shape [T, D] or [D]. Returns [2*D] tensor.
    """
    if x.dim() == 1:
        d = x.shape[0]
        mean = x
        std = torch.zeros(d, device=x.device)
        return torch.cat([mean, std], dim=0)
    # x: [T, D]
    mean = x.mean(dim=0)
    # robust std: add small eps to avoid NaNs
    std = x.std(dim=0, unbiased=False) + 1e-6
    return torch.cat([mean, std], dim=0)

class WhisperExtractor:
    def __init__(
        self,
        model_name: str = "large-v3",
        device: Optional[str] = None,
        pooling: str = "mean",
        crops: int = 0,
        crop_seconds: float = 5.0,
        verbose: bool = False,
    ):
        self.model_name = model_name
        self.pooling = pooling
        self.crops = max(0, int(crops))
        self.crop_seconds = float(crop_seconds)
        self.verbose = verbose

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = whisper.load_model(model_name, device=self.device)
        # 针对 SER 任务优化：删除不需要的 Decoder 以节省约 50% 显存
        if hasattr(self.model, "decoder"):
            del self.model.decoder
            torch.cuda.empty_cache()
        self.model.eval()
        self.model.requires_grad_(False)

    def extract_features(self, audio_path: str) -> np.ndarray:
        try:
            # Load audio and pad/trim it to fit 30 seconds (sample rate 16000)
            audio = whisper.load_audio(audio_path)
            audio = whisper.pad_or_trim(audio)

            # Set n_mels based on model size
            n_mels = self.model.dims.n_mels

            def embed_from_audio(arr: np.ndarray) -> torch.Tensor:
                # compute mel and encoder embeddings
                try:
                    mel = whisper.log_mel_spectrogram(arr, n_mels=n_mels).to(self.model.device)
                except TypeError:
                    # compatibility fallback for older whisper versions without n_mels arg
                    mel = whisper.log_mel_spectrogram(arr).to(self.model.device)
                with torch.no_grad():
                    emb = self.model.embed_audio(mel.unsqueeze(0))
                return emb.squeeze(0)

            # Multi-crop ensemble over audio to reduce dataset idiosyncrasy (optional)
            sr = 16000
            crop_len = int(self.crop_seconds * sr)
            collected: list[torch.Tensor] = []
            if self.crops > 0 and crop_len > 0 and audio.shape[0] >= crop_len:
                # evenly spaced crops across the padded/trimmed audio
                total = min(self.crops, max(1, audio.shape[0] // crop_len))
                step = max(1, (audio.shape[0] - crop_len) // max(1, total - 1)) if total > 1 else 1
                for i in range(total):
                    start = i * step
                    end = start + crop_len
                    if end > audio.shape[0]:
                        end = audio.shape[0]
                        start = end - crop_len
                    segment = audio[start:end]
                    enc = embed_from_audio(segment)
                    collected.append(enc)
            else:
                enc = embed_from_audio(audio)
                collected.append(enc)

            # Pool into a single vector
            pooled = []
            for enc in collected:
                if self.pooling == "mean_std":
                    pooled.append(_stat_pool(enc))
                else:
                    # default to simple mean pooling for backward compatibility
                    if enc.dim() == 2:
                        pooled.append(enc.mean(dim=0))
                    else:
                        pooled.append(enc)
            feat = torch.stack(pooled, dim=0).mean(dim=0)

            return feat.detach().cpu().numpy()
        except Exception as e:
            # 严格模式：不生成任何占位/虚假数据，直接返回 None
            # 上层 DataProcessor 将跳过该样本；若全部样本失败，数据准备阶段会报错。
            print(f"Error processing {audio_path}: {e}")
            return None

if __name__ == '__main__':
    # Example usage
    extractor = WhisperExtractor()
    # You need to have a sample audio file, e.g., 'sample.wav'
    # features = extractor.extract_features('sample.wav')
    # print(features.shape)
