import os
import numpy as np
import torch

# 1. Dataset에서 <eos> 토큰 확인하는 함수
def check_eos_token_in_vocab(dataset):
    eos_idx = dataset.vocab.get('<eos>', None)
    print(f"<eos> 토큰 인덱스: {eos_idx}")
    if eos_idx is None:
        print("경고: <eos> 토큰이 vocab에 없습니다!")
    else:
        # 샘플 토큰에서 <eos> 포함 여부 확인
        sample_tokens = dataset[0][1]  # 첫번째 샘플 토큰 tensor
        if eos_idx in sample_tokens:
            print("✅ 샘플 토큰에 <eos> 토큰이 포함되어 있습니다.")
        else:
            print("⚠️ 샘플 토큰에 <eos> 토큰이 없습니다. Dataset 인코딩 코드 확인 필요.")

# 2. CrossEntropyLoss의 ignore_index=0 이 <pad> 인덱스인지 확인 함수
def check_pad_index(dataset):
    # vocab에서 인덱스 0에 해당하는 토큰 확인
    pad_token = None
    for word, idx in dataset.vocab.items():
        if idx == 0:
            pad_token = word
            break
    print(f"인덱스 0에 해당하는 토큰: '{pad_token}'")
    if pad_token != '<pad>':
        print("경고: 인덱스 0이 <pad>가 아닙니다. 손실 함수 ignore_index 설정 확인 필요.")
    else:
        print("✅ 인덱스 0이 <pad> 토큰으로 정상 설정되어 있습니다.")

# 3. 학습률 출력 함수 (optimizer 객체 필요)
def print_learning_rate(optimizer):
    if optimizer is None:
        print("학습률 출력 불가: optimizer 객체가 없습니다.")
        return
    lr = optimizer.param_groups[0]['lr']
    print(f"현재 학습률: {lr:.6f}")
    if lr > 1e-4:
        print("⚠️ 학습률이 1e-4 보다 높습니다. Nan loss 발생 위험 있음.")
    else:
        print("✅ 학습률은 적절한 범위에 있습니다.")

# 4. 후처리된 keypoints 데이터에서 0 프레임 통계 출력 함수
def check_zero_frames_in_postprocessed_data(postprocessed_dir, max_samples=5):
    zero_frame_counts = []
    checked_samples = 0

    for root, _, files in os.walk(postprocessed_dir):
        for f in files:
            if f.endswith('_processed.npy'):
                filepath = os.path.join(root, f)
                arr = np.load(filepath)
                zero_frames = sum(np.all(frame == 0) for frame in arr)
                total_frames = arr.shape[0]
                zero_frame_counts.append(zero_frames / total_frames)
                print(f"{filepath}: 0 프레임 {zero_frames}개 / 총 {total_frames} 프레임 ({zero_frames/total_frames:.2%})")

                checked_samples +=1
                if checked_samples >= max_samples:
                    break
        if checked_samples >= max_samples:
            break

    if zero_frame_counts:
        avg_zero_ratio = sum(zero_frame_counts) / len(zero_frame_counts)
        print(f"\n평균 0 프레임 비율: {avg_zero_ratio:.2%} (샘플 {len(zero_frame_counts)}개 기준)")
    else:
        print("후처리 데이터 샘플을 찾을 수 없습니다.")

# ------------------------------
# 실행 예시 (각자 환경에 맞게 dataset, optimizer 정의 후 사용)
# ------------------------------

if __name__ == "__main__":
    # 직접 만든 Dataset 클래스 임포트 후 객체 생성
    from dataset.sign_dataset import SignLanguageDataset

    # Dataset 경로는 실제 경로로 변경해주세요
    dataset = SignLanguageDataset(
        keypoints_dir='./postprocessed_data',
        morpheme_dir='./postprocessed_data',
        max_seq_len=120
    )

    print("\n--- 1. <eos> 토큰 확인 ---")
    check_eos_token_in_vocab(dataset)

    print("\n--- 2. padding 인덱스 확인 ---")
    check_pad_index(dataset)

    print("\n--- 3. 학습률 확인 ---")
    # optimizer 예시 — 실제 사용하던 optimizer 객체로 바꾸세요
    optimizer = None  
    # 예) optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    print_learning_rate(optimizer)

    print("\n--- 4. 후처리된 데이터 0 프레임 통계 ---")
    # 후처리된 데이터 경로 변경
    postprocessed_dir = './postprocessed_data'
    check_zero_frames_in_postprocessed_data(postprocessed_dir, max_samples=5)
