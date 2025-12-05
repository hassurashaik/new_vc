# from dataclasses import dataclass

# import numpy as np
# import torch
# import torchaudio
# from pytorch_lightning import LightningDataModule
# from torch.utils.data import Dataset, DataLoader

# torch.set_num_threads(1)


# @dataclass
# class DataConfig:
#     filelist_path: str
#     sampling_rate: int
#     num_samples: int
#     batch_size: int
#     num_workers: int


# class VocosDataModule(LightningDataModule):
#     def __init__(self, train_params: DataConfig, val_params: DataConfig):
#         super().__init__()
#         self.train_config = train_params
#         self.val_config = val_params

#     def _get_dataloder(self, cfg: DataConfig, train: bool):
#         dataset = VocosDataset(cfg, train=train)
#         dataloader = DataLoader(
#             dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers, shuffle=train, pin_memory=True,
#         )
#         return dataloader

#     def train_dataloader(self) -> DataLoader:
#         return self._get_dataloder(self.train_config, train=True)

#     def val_dataloader(self) -> DataLoader:
#         return self._get_dataloder(self.val_config, train=False)


# class VocosDataset(Dataset):
#     def __init__(self, cfg: DataConfig, train: bool):
#         with open(cfg.filelist_path) as f:
#             self.filelist = f.read().splitlines()
#         self.sampling_rate = cfg.sampling_rate
#         self.num_samples = cfg.num_samples
#         self.train = train

#     def __len__(self) -> int:
#         return len(self.filelist)

#     def __getitem__(self, index: int) -> torch.Tensor:
#         audio_path = self.filelist[index]
#         y, sr = torchaudio.load(audio_path)
#         if y.size(0) > 1:
#             # mix to mono
#             y = y.mean(dim=0, keepdim=True)
#         gain = np.random.uniform(-1, -6) if self.train else -3
#         y, _ = torchaudio.sox_effects.apply_effects_tensor(y, sr, [["norm", f"{gain:.2f}"]])
#         if sr != self.sampling_rate:
#             y = torchaudio.functional.resample(y, orig_freq=sr, new_freq=self.sampling_rate)
#         if y.size(-1) < self.num_samples:
#             pad_length = self.num_samples - y.size(-1)
#             padding_tensor = y.repeat(1, 1 + pad_length // y.size(-1))
#             y = torch.cat((y, padding_tensor[:, :pad_length]), dim=1)
#         elif self.train:
#             start = np.random.randint(low=0, high=y.size(-1) - self.num_samples + 1)
#             y = y[:, start : start + self.num_samples]
#         else:
#             # During validation, take always the first segment for determinism
#             y = y[:, : self.num_samples]

#         return y[0]
from dataclasses import dataclass

import numpy as np
import torch
import torchaudio
from pytorch_lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(1)


@dataclass
class DataConfig:
    filelist_path: str
    sampling_rate: int
    num_samples: int
    batch_size: int
    num_workers: int


class VocosDataModule(LightningDataModule):
    def __init__(self, train_params: DataConfig, val_params: DataConfig):
        super().__init__()
        self.train_config = train_params
        self.val_config = val_params

    def _get_dataloder(self, cfg: DataConfig, train: bool) -> DataLoader:
        dataset = VocosDataset(cfg, train=train)
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            shuffle=train,
            pin_memory=False,  # on CPU; avoid useless warning
        )
        return dataloader

    def train_dataloader(self) -> DataLoader:
        return self._get_dataloder(self.train_config, train=True)

    def val_dataloader(self) -> DataLoader:
        return self._get_dataloder(self.val_config, train=False)


class VocosDataset(Dataset):
    def __init__(self, cfg: DataConfig, train: bool):
        with open(cfg.filelist_path) as f:
            self.filelist = f.read().splitlines()
        self.sampling_rate = cfg.sampling_rate
        self.num_samples = cfg.num_samples
        self.train = train

    def __len__(self) -> int:
        return len(self.filelist)

    def _apply_random_gain_db(self, y: torch.Tensor, gain_db: float) -> torch.Tensor:
        """
        Approximate SoX 'norm' to a target peak level in dBFS.

        Args:
            y: (1, T) waveform
            gain_db: negative dB value, e.g. -3.0

        Returns:
            normalized waveform (1, T)
        """
        peak = y.abs().max()
        if peak <= 0:
            return y
        # target peak amplitude in linear scale
        target_linear = 10.0 ** (gain_db / 20.0)
        y = y / peak * target_linear
        return y

    def __getitem__(self, index: int) -> torch.Tensor:
        audio_path = self.filelist[index]
        y, sr = torchaudio.load(audio_path)  # y: (C, T)

        # mix to mono if needed
        if y.size(0) > 1:
            y = y.mean(dim=0, keepdim=True)  # (1, T)

        # Random gain in dB (train) or fixed -3 dB (val)
        gain_db = float(np.random.uniform(-1.0, -6.0)) if self.train else -3.0
        y = self._apply_random_gain_db(y, gain_db)

        # Resample if needed
        if sr != self.sampling_rate:
            y = torchaudio.functional.resample(
                y,
                orig_freq=sr,
                new_freq=self.sampling_rate,
            )

        # Ensure fixed length (num_samples)
        if y.size(-1) < self.num_samples:
            # Repeat-pad if too short
            pad_length = self.num_samples - y.size(-1)
            padding_tensor = y.repeat(1, 1 + pad_length // y.size(-1))
            y = torch.cat((y, padding_tensor[:, :pad_length]), dim=1)
        elif self.train:
            # Random crop during training
            start = np.random.randint(low=0, high=y.size(-1) - self.num_samples + 1)
            y = y[:, start : start + self.num_samples]
        else:
            # Deterministic first segment for validation
            y = y[:, : self.num_samples]

        # Return mono waveform as (T,)
        return y[0]
