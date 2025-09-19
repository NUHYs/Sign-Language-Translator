import torch
import torch.nn as nn
from dataset.sign_dataset import SignLanguageDataset  # 기존 만든 Dataset

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class SignLanguageTransformer(nn.Module):
    def __init__(self, input_dim, vocab_size, d_model=256, nhead=8,
                 num_encoder_layers=3, num_decoder_layers=3,
                 dim_feedforward=512, max_len=120, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.input_linear = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          dim_feedforward=dim_feedforward,
                                          dropout=dropout,
                                          batch_first=True)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_decoder = PositionalEncoding(d_model, max_len)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        # src: (batch, seq_len_src, input_dim)
        # tgt: (batch, seq_len_tgt)
        src = self.input_linear(src) * torch.sqrt(torch.tensor(self.d_model, device=src.device, dtype=torch.float32))
        src = self.pos_encoder(src)

        tgt_emb = self.embedding(tgt) * torch.sqrt(torch.tensor(self.d_model, device=tgt.device, dtype=torch.float32))
        tgt_emb = self.pos_decoder(tgt_emb)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_emb.size(1)).to(tgt.device)

        output = self.transformer(src, tgt_emb, tgt_mask=tgt_mask)
        output = self.fc_out(output)
        return output

def evaluate_accuracy(model, dataset, device='cpu', max_len=120):
    """
    모델을 사용해 dataset 전체를 평가하여 토큰 정확도, 시퀀스 정확도 반환.

    Args:
        model: 학습된 SignLanguageTransformer 모델
        dataset: SignLanguageDataset 인스턴스
        device: 'cpu' 또는 'cuda'
        max_len: 최대 생성 토큰 길이

    Returns:
        token_acc: 전체 유효 토큰 대비 정확히 맞춘 토큰 비율 (float)
        seq_acc: 전체 시퀀스 중 완전 일치한 비율 (float)
    """

    model.eval()

    vocab = dataset.vocab
    inv_vocab = {idx: word for word, idx in vocab.items()}
    pad_idx = vocab.get('<pad>', 0)
    eos_idx = vocab.get('<eos>', None)

    total_tokens = 0
    correct_tokens = 0
    total_seqs = 0
    correct_seqs = 0

    with torch.no_grad():
        for i in range(len(dataset)):
            keypoints, tokens = dataset[i]
            # keypoints: (seq_len, feat_dim) or (feat_dim, seq_len) - 확인 후 맞게 변환 필요
            # batch 형태로 넣으려면 unsqueeze(0)
            src = keypoints.unsqueeze(0).to(device)  # (1, seq_len, feat_dim)
            # 디코더 시작 토큰으로 학습 첫 토큰 사용
            start_token = tokens[0].unsqueeze(0).to(device)  # (1,)
            generated = [start_token.item()]

            for step in range(max_len):
                tgt = torch.tensor([generated], dtype=torch.long, device=device)  # (batch=1, seq_len)
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(device)

                output = model(src, tgt)  # (1, seq_len, vocab_size)
                next_token_logits = output[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1).item()

                if eos_idx is not None and next_token == eos_idx:
                    break

                generated.append(next_token)

            # 평가 기준: padding과 eos 제외한 부분만 비교
            pred_tokens = generated[1:]  # 시작 토큰 제외
            if eos_idx in pred_tokens:
                eos_pos = pred_tokens.index(eos_idx)
                pred_tokens = pred_tokens[:eos_pos]

            true_tokens = tokens[1:].tolist()  # 정답도 시작 토큰 제외
            if eos_idx in true_tokens:
                eos_pos = true_tokens.index(eos_idx)
                true_tokens = true_tokens[:eos_pos]

            # 토큰 단위 정확도 계산
            length = min(len(pred_tokens), len(true_tokens))
            for t in range(length):
                if pred_tokens[t] == true_tokens[t]:
                    correct_tokens += 1
            total_tokens += max(len(pred_tokens), len(true_tokens))

            # 시퀀스 단위 정확도 계산 (완전히 일치하는 경우)
            if pred_tokens == true_tokens:
                correct_seqs += 1
            total_seqs += 1

    token_acc = correct_tokens / total_tokens if total_tokens > 0 else 0.0
    seq_acc = correct_seqs / total_seqs if total_seqs > 0 else 0.0

    return token_acc, seq_acc


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset = SignLanguageDataset(
        keypoints_dir='./postprocessed_data',
        morpheme_dir='./postprocessed_data',
        max_seq_len=120
    )

    input_dim = 411
    vocab_size = len(dataset.vocab)

    model = SignLanguageTransformer(input_dim=input_dim, vocab_size=vocab_size)
    model.load_state_dict(torch.load('sign_transformer_model.pth', map_location=device))
    model.to(device)

    token_acc, seq_acc = evaluate_accuracy(model, dataset, device=device)
    print(f"Token-level Accuracy: {token_acc:.4f}")
    print(f"Sequence-level Accuracy: {seq_acc:.4f}")
