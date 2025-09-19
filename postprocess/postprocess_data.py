import os
import numpy as np

def normalize_keypoints(seq):
    """좌표값을 0~1 범위로 정규화"""
    min_val = np.nanmin(seq)
    max_val = np.nanmax(seq)
    if max_val - min_val == 0:
        return seq
    return (seq - min_val) / (max_val - min_val)

def interpolate_missing_frames(seq):
    """NaN이나 전체 0 프레임을 앞/뒤 평균으로 보정"""
    seq = seq.copy()
    for i in range(len(seq)):
        if np.all(seq[i] == 0) or np.isnan(seq[i]).any():
            if i == 0:
                seq[i] = seq[i+1]
            elif i == len(seq)-1:
                seq[i] = seq[i-1]
            else:
                seq[i] = (seq[i-1] + seq[i+1]) / 2
    return seq

def pad_or_trim_sequence(seq, target_len):
    """시퀀스 길이를 target_len에 맞춰 조정"""
    cur_len = seq.shape[0]
    if cur_len == target_len:
        return seq
    elif cur_len > target_len:
        return seq[:target_len]
    else:
        pad_len = target_len - cur_len
        pad = np.zeros((pad_len, seq.shape[1]), dtype=seq.dtype)
        return np.vstack([seq, pad])

def postprocess_all_data(preprocessed_base_dir, save_dir, target_len=100):
    """
    모든 전처리 .npy 파일을 불러와서 후처리 후 저장
    :param preprocessed_base_dir: 전처리 데이터 루트 폴더
    :param save_dir: 후처리 결과 저장 폴더
    :param target_len: 시퀀스 길이 설정
    """
    os.makedirs(save_dir, exist_ok=True)

    for root, dirs, files in os.walk(preprocessed_base_dir):
        for file in files:
            if file.endswith("_processed.npy"):
                keypoints_path = os.path.join(root, file)
                morpheme_path = keypoints_path.replace("_processed.npy", "_morpheme.npy")

                # keypoints 로드
                keypoints_seq = np.load(keypoints_path)

                # 1) 정규화
                keypoints_seq = normalize_keypoints(keypoints_seq)

                # 2) 누락 프레임 보정
                keypoints_seq = interpolate_missing_frames(keypoints_seq)

                # 3) 길이 맞추기
                keypoints_seq = pad_or_trim_sequence(keypoints_seq, target_len)

                # 저장 경로 만들기
                rel_path = os.path.relpath(keypoints_path, preprocessed_base_dir)
                save_keypoints_path = os.path.join(save_dir, rel_path)
                os.makedirs(os.path.dirname(save_keypoints_path), exist_ok=True)

                # keypoints 저장
                np.save(save_keypoints_path, keypoints_seq)

                # morpheme도 그대로 복사
                if os.path.exists(morpheme_path):
                    rel_morph_path = os.path.relpath(morpheme_path, preprocessed_base_dir)
                    save_morph_path = os.path.join(save_dir, rel_morph_path)
                    os.makedirs(os.path.dirname(save_morph_path), exist_ok=True)
                    morpheme_tokens = np.load(morpheme_path, allow_pickle=True)
                    np.save(save_morph_path, morpheme_tokens)

                print(f"Postprocessed and saved: {save_keypoints_path}")

# ⚡ 실행 예시
if __name__ == "__main__":
    postprocess_all_data(
        preprocessed_base_dir="./preprocessed_data",  # 전처리 데이터 경로
        save_dir="./postprocessed_data",              # 후처리 데이터 저장 경로
        target_len=120                                # 모든 시퀀스를 120프레임 길이로 맞춤
    )