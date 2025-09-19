import cv2
import torch
import numpy as np
import torch.nn as nn
import mediapipe as mp
from collections import deque
from dataset.sign_dataset import SignLanguageDataset  # 기존 Dataset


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
        return x + self.pe[:, :x.size(1), :]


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
        src = self.input_linear(src) * torch.sqrt(torch.tensor(self.d_model, device=src.device))
        src = self.pos_encoder(src)

        tgt_emb = self.embedding(tgt) * torch.sqrt(torch.tensor(self.d_model, device=tgt.device))
        tgt_emb = self.pos_decoder(tgt_emb)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_emb.size(1)).to(tgt.device)

        output = self.transformer(src, tgt_emb, tgt_mask=tgt_mask)
        output = self.fc_out(output)
        return output


def greedy_decode_batch_with_start_tokens(model, src_batch, vocab, dataset, max_len=120, device='cpu'):
    model.eval()
    inv_vocab = {idx: word for word, idx in vocab.items()}
    eos_idx = vocab.get('<eos>', None)
    batch_size = src_batch.size(0)

    start_tokens = []
    for i in range(batch_size):
        _, tokens = dataset[i]
        start_tokens.append(tokens[0].item())

    generated = [[tok] for tok in start_tokens]
    src_batch = src_batch.to(device)

    with torch.no_grad():
        for step in range(max_len):
            tgt = torch.tensor(generated, dtype=torch.long, device=device)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(device)
            output = model(src_batch, tgt)
            next_token_logits = output[:, -1, :]
            next_tokens = torch.argmax(next_token_logits, dim=-1).tolist()

            for i in range(batch_size):
                if eos_idx is not None and eos_idx in generated[i]:
                    continue
                generated[i].append(next_tokens[i])

            if eos_idx is not None and all(eos_idx in gen for gen in generated):
                break

    results = []
    for gen in generated:
        tokens = gen[1:]
        if eos_idx is not None and eos_idx in tokens:
            eos_pos = tokens.index(eos_idx)
            tokens = tokens[:eos_pos] if eos_pos > 0 else [tokens[0]]
        words = [inv_vocab.get(tok, '<unk>') for tok in tokens]
        results.append(words)
    return results


# MediaPipe Pose 33개 랜드마크 중 학습에 사용된 25개 인덱스 (임의 선택 예시)
selected_pose_landmark_indices = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24
]


def extract_411_keypoints_from_frame(image, pose, hands, face_mesh):
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Pose - 25 points * 3 coords from selected indices
    pose_results = pose.process(img_rgb)
    pose_kps = []
    if pose_results.pose_landmarks:
        for idx in selected_pose_landmark_indices:
            lm = pose_results.pose_landmarks.landmark[idx]
            pose_kps.extend([lm.x, lm.y, lm.z])
    else:
        pose_kps = [0.0] * (25 * 3)

    # Hands (left and right)
    hands_results = hands.process(img_rgb)
    left_hand_kps = [0.0] * (21 * 3)
    right_hand_kps = [0.0] * (21 * 3)
    if hands_results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(hands_results.multi_hand_landmarks, hands_results.multi_handedness):
            label = handedness.classification[0].label
            kps = []
            for lm in hand_landmarks.landmark:
                kps.extend([lm.x, lm.y, lm.z])
            if label == 'Left':
                left_hand_kps = kps
            elif label == 'Right':
                right_hand_kps = kps

    # Face mesh - first 70 points * 3 coords
    face_results = face_mesh.process(img_rgb)
    face_kps = []
    if face_results.multi_face_landmarks:
        face_landmarks = face_results.multi_face_landmarks[0]
        for i, lm in enumerate(face_landmarks.landmark):
            if i >= 70:
                break
            face_kps.extend([lm.x, lm.y, lm.z])
        if len(face_kps) < 70 * 3:
            face_kps.extend([0.0] * (70*3 - len(face_kps)))
    else:
        face_kps = [0.0] * (70 * 3)

    features = np.array(face_kps + pose_kps + left_hand_kps + right_hand_kps, dtype=np.float32)
    return features


# 상수 및 MediaPipe 초기화
SEQUENCE_LENGTH = 120
FEATURE_DIM = 411

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh

pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = SignLanguageDataset(
    keypoints_dir='./postprocessed_data',
    morpheme_dir='./postprocessed_data',
    max_seq_len=SEQUENCE_LENGTH
)
model = SignLanguageTransformer(input_dim=FEATURE_DIM, vocab_size=len(dataset.vocab))
model.load_state_dict(torch.load('sign_transformer_model.pth', map_location=device))
model.to(device)
model.eval()

keypoint_buffer = deque(maxlen=SEQUENCE_LENGTH)


def predict_from_buffer(buffer):
    input_np = np.array(buffer, dtype=np.float32)
    input_tensor = torch.tensor(input_np).unsqueeze(0).to(device)
    with torch.no_grad():
        predicted_words = greedy_decode_batch_with_start_tokens(
            model, input_tensor, dataset.vocab, dataset,
            max_len=SEQUENCE_LENGTH, device=device
        )[0]
    return predicted_words


cap = cv2.VideoCapture(0)
print("실시간 수화 번역기 시작. 종료하려면 'q'를 누르세요.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("프레임 수신 실패")
            break

        features = extract_411_keypoints_from_frame(frame, pose, hands, face_mesh)
        keypoint_buffer.append(features)

        if len(keypoint_buffer) == SEQUENCE_LENGTH:
            words = predict_from_buffer(keypoint_buffer)
            if '<eos>' not in words:
                print("예측 결과:", ' '.join(words))

        cv2.imshow("수화 번역기", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    hands.close()
    face_mesh.close()
