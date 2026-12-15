"""Frozen pretrained encoders: CLIP (video frames) and CLAP (audio waveform)."""
import numpy as np
import torch
import torch.nn as nn


class FrozenMultimodalEncoder(nn.Module):
    """Extracts frame-level CLIP features (16 x 768) and a global CLAP feature (1 x 512).

    Both encoders are kept frozen and run under ``torch.no_grad``.
    """

    def __init__(self, clip_name: str = "ViT-L/14", clap_ckpt: str = None, device: str = "cuda"):
        super().__init__()
        import clip
        import laion_clap

        self.device = device
        self.clip, _ = clip.load(clip_name, device=device)
        self.clap = laion_clap.CLAP_Module(enable_fusion=False).to(device)
        if clap_ckpt:
            self.clap.load_ckpt(clap_ckpt)
        else:
            self.clap.load_ckpt()                    # default LAION-CLAP checkpoint
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):              # encoders stay in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, frames: torch.Tensor, waveform: torch.Tensor):
        """frames: (B, T, 3, 224, 224) CLIP-preprocessed; waveform: (B, S)."""
        bsz, num_frames = frames.shape[:2]
        video = self.clip.encode_image(frames.flatten(0, 1)).view(bsz, num_frames, -1)
        audio = self.clap.get_audio_embedding_from_data(x=waveform.float(), use_tensor=True)
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio)
        return video, audio.to(frames.device).unsqueeze(1)
