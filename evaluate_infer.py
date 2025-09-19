import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset.sign_dataset import SignLanguageDataset  # 기존 만든 Dataset

# Transformer 및 PositionalEncoding 클래스는 이전 코드 재활용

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

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for keypoints, tokens in dataloader:
            keypoints = keypoints.to(device)
            tokens = tokens.to(device)
            tgt_input = tokens[:, :-1]
            tgt_output = tokens[:, 1:]
            outputs = model(keypoints, tgt_input)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), tgt_output.reshape(-1))
            total_loss += loss.item()
    return total_loss / len(dataloader)

def generate_tokens(model, src, vocab, max_len=120, device='cpu'):
    '''
    그리디 방식 토큰 생성. 
    src: keypoints 시퀀스, (1, seq_len, feat_dim)
    vocab: 단어->인덱스 dict
    '''
    model.eval()
    inv_vocab = {idx:word for word, idx in vocab.items()}
    pad_idx = vocab.get('<pad>', 0)
    eos_idx = vocab.get('<eos>', None)  # 필요 시 추가

    generated = [pad_idx]  # 시작 토큰이 명확하지 않으면 pad_idx로 시작

    src = src.to(device)

    with torch.no_grad():
        for _ in range(max_len):
            tgt = torch.tensor(generated, dtype=torch.long, device=device).unsqueeze(0)  # (1, cur_len)
            output = model(src, tgt)  # (1, seq_len, vocab_size)
            print(_)
            next_token_logits = output[0, -1, :]
            next_token = torch.argmax(next_token_logits).item()
            generated.append(next_token)
            if eos_idx and next_token == eos_idx:
                break

    words = [inv_vocab.get(tok, '<unk>') for tok in generated[1:]]  # 시작 토큰 제외
    return words

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset & DataLoader (검증용 혹은 테스트용 셋 분리 필요)
    dataset = SignLanguageDataset(
        keypoints_dir='./postprocessed_data',
        morpheme_dir='./postprocessed_data',
        max_seq_len=120
    )
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    input_dim = 411
    vocab_size = len(dataset.vocab)

    model = SignLanguageTransformer(input_dim, vocab_size)
    model.load_state_dict(torch.load('sign_transformer_model.pth', map_location=device))
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    val_loss = evaluate(model, dataloader, criterion, device)
    print(f"Validation Loss: {val_loss:.4f}")

    # 한 샘플 추론 예시
    keypoints_sample, _ = dataset[0]
    keypoints_sample = keypoints_sample.unsqueeze(0)  # 배치 차원 추가
    predicted_words = generate_tokens(model, keypoints_sample, dataset.vocab, max_len=120, device=device)
    print("Predicted tokens:", predicted_words)