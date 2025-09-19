import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset.sign_dataset import SignLanguageDataset

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class SignLanguageTransformer(nn.Module):
    def __init__(self, input_dim, vocab_size, d_model=256, nhead=8,
                 num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512, max_len=120, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Input linear transform for keypoints features to d_model dims
        self.input_linear = nn.Linear(input_dim, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          dim_feedforward=dim_feedforward,
                                          dropout=dropout)
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_decoder = PositionalEncoding(d_model, max_len)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        """
        src: (batch_size, seq_len_src, input_dim)
        tgt: (batch_size, seq_len_tgt) - token indices
        """
        src = self.input_linear(src) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
        src = self.pos_encoder(src)
        src = src.transpose(0, 1)  # Transformer expects (seq_len, batch, d_model)

        tgt_emb = self.embedding(tgt) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
        tgt_emb = self.pos_decoder(tgt_emb)
        tgt_emb = tgt_emb.transpose(0, 1)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_emb.size(0)).to(tgt.device)

        output = self.transformer(src, tgt_emb, tgt_mask=tgt_mask)
        output = output.transpose(0,1)  # (batch, seq, d_model)
        output = self.fc_out(output)
        return output

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch_idx, (keypoints, tokens) in enumerate(dataloader):
        print(f"Processing batch {batch_idx}")
        keypoints = keypoints.to(device)
        tokens = tokens.to(device)

        optimizer.zero_grad()

        tgt_input = tokens[:, :-1]
        tgt_output = tokens[:, 1:]

        output = model(keypoints, tgt_input)
        loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(f"Batch {batch_idx} Loss: {loss.item():.4f}")
    return total_loss / len(dataloader)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    dataset = SignLanguageDataset(
        keypoints_dir='./postprocessed_data',
        morpheme_dir='./postprocessed_data',
        max_seq_len=120
    )
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)


    input_dim = 411  # 후처리된 keypoints 특징차원
    vocab_size = len(dataset.vocab)
    print(f"Vocabulary Size: {vocab_size}")

    model = SignLanguageTransformer(input_dim=input_dim, vocab_size=vocab_size)
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # pad 인덱스 무시

    epochs = 10
    for epoch in range(epochs):
        loss = train_epoch(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")

    torch.save(model.state_dict(), "sign_transformer_model.pth")
    print("Model training completed and saved.")

if __name__ == "__main__":
    main()