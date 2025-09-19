import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class SignLanguageDataset(Dataset):
    def __init__(self, keypoints_dir, morpheme_dir, vocab=None, max_seq_len=120):
        """
        :param keypoints_dir: 후처리된 keypoints npy 파일이 있는 폴더 루트
        :param morpheme_dir: 후처리된 형태소 npy 파일이 있는 폴더 루트 (keypoints_dir와 구조 동일)
        :param vocab: dict(str->int), 단어->인덱스 매핑, 없으면 새로 생성
        :param max_seq_len: 시퀀스 최대 길이 (패딩 혹은 자름)
        """
        self.keypoints_dir = keypoints_dir
        self.morpheme_dir = morpheme_dir
        self.max_seq_len = max_seq_len

        # 키포인트와 형태소 쌍 파일 리스트 수집
        self.samples = []
        for root, _, files in os.walk(keypoints_dir):
            for fname in files:
                if fname.endswith('_processed.npy'):
                    kp_path = os.path.join(root, fname)
                    morph_path = kp_path.replace('_processed.npy', '_morpheme.npy').replace(keypoints_dir, morpheme_dir, 1)
                    if os.path.exists(morph_path):
                        self.samples.append((kp_path, morph_path))

        # 어휘집 없으면 새로 만들기
        if vocab is None:
            self.vocab = self.build_vocab()
        else:
            self.vocab = vocab
        
        self.pad_idx = 0  # 패딩 토큰 인덱스

    def build_vocab(self):
        vocab = {'<pad>': 0, '<unk>': 1, '<eos>': 2}  # <eos> 추가
        idx = 3
        for _, morph_path in self.samples:
            tokens = np.load(morph_path, allow_pickle=True)
            for token_info in tokens:
                for word in token_info['words']:
                    if word not in vocab:
                        vocab[word] = idx
                        idx += 1
        return vocab

    def encode_tokens(self, tokens):
        encoded = []
        for token_info in tokens:
            for word in token_info['words']:
                idx = self.vocab.get(word, self.vocab['<unk>'])
                encoded.append(idx)
        encoded.append(self.vocab['<eos>'])  # <eos> 토큰 추가
        if len(encoded) < self.max_seq_len:
            encoded += [self.pad_idx] * (self.max_seq_len - len(encoded))
        else:
            encoded = encoded[:self.max_seq_len]
        return torch.tensor(encoded, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        kp_path, morph_path = self.samples[idx]
        keypoints = np.load(kp_path)  # shape: (seq_len, feature_dim)
        tokens = np.load(morph_path, allow_pickle=True)

        # 시퀀스 길이 맞춤 (패딩 or 자르기)
        if keypoints.shape[0] < self.max_seq_len:
            pad_len = self.max_seq_len - keypoints.shape[0]
            pad = np.zeros((pad_len, keypoints.shape[1]), dtype=keypoints.dtype)
            keypoints = np.vstack([keypoints, pad])
        else:
            keypoints = keypoints[:self.max_seq_len]

        # 키포인트 텐서 변환
        keypoints_tensor = torch.tensor(keypoints, dtype=torch.float32)
        tokens_tensor = self.encode_tokens(tokens)

        return keypoints_tensor, tokens_tensor

if __name__ == '__main__':
    dataset = SignLanguageDataset(
        keypoints_dir='./postprocessed_data',
        morpheme_dir='./postprocessed_data',
        max_seq_len=120
    )
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    for batch_idx, (keypoints_batch, tokens_batch) in enumerate(dataloader):
        print(f"Batch {batch_idx}")
        print(f"Keypoints batch shape: {keypoints_batch.shape}")  # (batch, seq_len, feat_dim)
        print(f"Tokens batch shape: {tokens_batch.shape}")        # (batch, seq_len)
        if batch_idx == 0:
            break