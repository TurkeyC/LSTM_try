import torchaudio
import torch
from torch.utils.data import Dataset
import glob
from typing import Tuple, List
import numpy as np


def my_collate(batch):
    mfcc = [item[0] for item in batch]
    target = [item[1] for item in batch]
    mfcc_size = [item[2] for item in batch]
    return [mfcc, target, mfcc_size]


class AudioDataset(Dataset):
    def __init__(self, wav_path: str, n_mfcc: int = 13, max_length: int = 191):
        super(AudioDataset, self).__init__()
        wav_files = glob.glob(wav_path + "*.wav")
        
        # 命令标签映射
        self.label_dict = {
            "start": 0,
            "stop": 1,
            "left": 2,
            "right": 3,
            "speedup": 4,
            "speeddown": 5,
            "straight": 6,
            "back": 7,
        }
        
        wav_list = []
        for wav_file in wav_files:
            for name, label in self.label_dict.items():
                if name in wav_file:
                    wav_list.append((wav_file, label))

        self.wav_list = wav_list
        self.n_mfcc = n_mfcc
        self.max_length = max_length

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
        wav, label = self.wav_list[index]
        waveform, sample_rate = torchaudio.load(wav, normalize=True)
        
        # 转换为MFCC特征
        transform = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=self.n_mfcc,
            melkwargs={
                "n_fft": 400,
                "hop_length": 160,
                "n_mels": 23,
                "center": False,
            },
        )
        mfcc = transform(waveform)
        mfcc_size = mfcc.size()[2]  # max length 191
        
        # 零填充到固定长度
        if mfcc_size < self.max_length:
            padding = torch.zeros([1, self.n_mfcc, self.max_length - mfcc_size])
            mfcc = torch.cat((mfcc, padding), 2)
        elif mfcc_size > self.max_length:
            # 如果超过最大长度则截断
            mfcc = mfcc[:, :, :self.max_length]
            
        return mfcc, label, min(mfcc_size, self.max_length)

    def __len__(self) -> int:
        return len(self.wav_list)


if __name__ == "__main__":
    # 示例用法
    path = "./dataset/"
    data = AudioDataset(path, n_mfcc=13, max_length=191)
    print(f"Dataset size: {len(data)}")
    print(f"Sample: {data[0][0].shape}, label: {data[0][1]}, size: {data[0][2]}")