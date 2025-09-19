import os
import numpy as np

def check_postprocessed_data(postprocessed_dir, target_len=None, sample_check=5):
    """
    후처리 데이터 상태 확인
    :param postprocessed_dir: 후처리 데이터가 저장된 루트 폴더
    :param target_len: 시퀀스 길이 검증 (None이면 길이 검사 스킵)
    :param sample_check: 확인할 샘플 개수
    """
    processed_files = []
    total_files = 0
    issues = []

    for root, dirs, files in os.walk(postprocessed_dir):
        for file in files:
            if file.endswith("_processed.npy"):
                total_files += 1
                keypoints_path = os.path.join(root, file)
                arr = np.load(keypoints_path)

                # 1) 0~1 범위 확인
                min_val, max_val = np.min(arr), np.max(arr)
                if min_val < 0 or max_val > 1:
                    issues.append((keypoints_path, f"정규화 범위 초과: min={min_val}, max={max_val}"))

                # 2) 길이 확인
                if target_len is not None and arr.shape[0] != target_len:
                    issues.append((keypoints_path, f"길이 불일치: {arr.shape[0]} (target={target_len})"))

                # 3) NaN 또는 all-zero 프레임 확인
                nan_count = np.isnan(arr).sum()
                zero_frames = np.sum([np.all(f == 0) for f in arr])
                if nan_count > 0:
                    issues.append((keypoints_path, f"NaN 값 존재: {nan_count}개"))
                if zero_frames > 0:
                    issues.append((keypoints_path, f"0으로만 구성된 프레임 개수: {zero_frames}"))

                # 샘플 출력용
                if len(processed_files) < sample_check:
                    processed_files.append((keypoints_path, arr))

    # 결과 출력
    print(f"총 처리 파일 수: {total_files}")
    if issues:
        print(f"🚨 문제 발견 {len(issues)}건:")
        for path, msg in issues:
            print(f"- {path}: {msg}")
    else:
        print("✅ 모든 파일이 정규화 범위, 길이, 결측프레임 보정 기준을 만족합니다.")

    # 몇 개 샘플 출력
    print("\n[샘플 데이터 확인]")
    for path, arr in processed_files:
        print(f"파일: {path}")
        print(f"  shape: {arr.shape}")
        print(f"  min: {np.min(arr):.4f}, max: {np.max(arr):.4f}")
        print(f"  첫 프레임 값: {arr[0][:10]} ...")  # 앞 10개만 출력
        print()

if __name__ == "__main__":
    # 실행 예시
    check_postprocessed_data(
        postprocessed_dir="./postprocessed_data",  # 후처리 데이터 폴더 경로
        target_len=120,                            # 후처리 때 설정한 시퀀스 길이
        sample_check=3                             # 샘플 3개 출력
    )