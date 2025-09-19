import os
import json
import numpy as np


def convert_keypoints_to_vector(keypoints_json):
    people = keypoints_json.get('people', {})
    vectors = []
    for key in ['face_keypoints_2d', 'pose_keypoints_2d', 'hand_left_keypoints_2d', 'hand_right_keypoints_2d']:
        points = people.get(key, [])
        vectors.extend(points)
    return np.array(vectors, dtype=np.float32)


def build_time_series_keypoints_from_files(json_filepaths):
    seq_vectors = []
    for path in sorted(json_filepaths):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                frame_json = json.load(f)
            vec = convert_keypoints_to_vector(frame_json)
            seq_vectors.append(vec)
        except Exception as e:
            print(f"Warning: Skipping frame due to JSON read error in file {path}: {e}")
    if not seq_vectors:
        raise ValueError("No valid keypoints frames found to build time series")
    return np.stack(seq_vectors)


def extract_morpheme_tokens(morpheme_json):
    tokens = []
    for entry in morpheme_json.get('data', []):
        start = entry.get('start', 0)
        end = entry.get('end', 0)
        attributes = entry.get('attributes', [])
        words = [attr['name'] for attr in attributes if 'name' in attr]
        tokens.append({"start": start, "end": end, "words": words})
    return tokens


def create_save_path(base_dir, speaker_id, experiment_id, camera_pos):
    folder = os.path.join(base_dir, speaker_id, experiment_id)
    os.makedirs(folder, exist_ok=True)
    filename = f"{speaker_id}_{experiment_id}_{camera_pos}_processed.npy"
    return os.path.join(folder, filename)

def preprocess_and_save(keypoints_dir, morpheme_dir, save_base_dir,
                        speaker_id, experiment_id, camera_pos):
    keypoints_path = os.path.join(keypoints_dir, speaker_id, f"{experiment_id}_{camera_pos}")
    keypoints_files = [os.path.join(keypoints_path, f) for f in os.listdir(keypoints_path)
                       if f.endswith('_keypoints.json')]
    if not keypoints_files:
        raise FileNotFoundError(f"No keypoints files found in {keypoints_path}")

    keypoints_seq = build_time_series_keypoints_from_files(keypoints_files)

    morpheme_filename = f"{experiment_id}_{camera_pos}_morpheme.json"
    morpheme_filepath = os.path.join(morpheme_dir, speaker_id, morpheme_filename)

    # print(f"Morpheme file path: {morpheme_filepath}")
    # print(f"File exists? {os.path.exists(morpheme_filepath)}")

    if not os.path.exists(morpheme_filepath):
        raise FileNotFoundError(f"Morpheme file not found: {morpheme_filepath}")

    try:
        with open(morpheme_filepath, 'r', encoding='utf-8') as f:
            morpheme_json = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load morpheme JSON {morpheme_filepath}: {e}")

    morpheme_tokens = extract_morpheme_tokens(morpheme_json)

    save_path = create_save_path(save_base_dir, speaker_id, experiment_id, camera_pos)
    np.save(save_path, keypoints_seq)
    morpheme_save_path = save_path.replace('_processed.npy', '_morpheme.npy')
    np.save(morpheme_save_path, morpheme_tokens)

    # print(f"Preprocessed keypoints saved to: {save_path}")
    # print(f"Preprocessed morpheme tokens saved to: {morpheme_save_path}")
    return (save_path, morpheme_save_path)



def parse_session_dir(session_dir):
    parts = session_dir.split('_')
    if len(parts) < 2:
        raise ValueError(f"session_dir 이름에 '_'가 없어 파싱 불가능: {session_dir}")
    camera_pos = parts[-1]
    experiment_id = '_'.join(parts[:-1])
    return experiment_id, camera_pos


def preprocess_all_data(keypoints_base_dir, morpheme_base_dir, save_base_dir):
    processed_files = []
    speaker_dirs = sorted(os.listdir(keypoints_base_dir))
    for speaker in speaker_dirs:
        speaker_path = os.path.join(keypoints_base_dir, speaker)
        if not os.path.isdir(speaker_path):
            continue
        session_dirs = sorted(os.listdir(speaker_path))
        for session_dir in session_dirs:
            session_path = os.path.join(speaker_path, session_dir)
            if not os.path.isdir(session_path):
                continue
            if '_' not in session_dir:
                continue
            try:
                experiment_id, camera_pos = parse_session_dir(session_dir)
            except Exception as e:
                print(f"Warning: Skipping session_dir with invalid format '{session_dir}': {e}")
                continue
            try:
                paths = preprocess_and_save(
                    keypoints_base_dir, morpheme_base_dir, save_base_dir,
                    speaker, experiment_id, camera_pos
                )
                processed_files.append(paths)
                print(f"Processed: {speaker} {experiment_id} {camera_pos}")
            except Exception as e:
                print(f"Error processing {speaker} {experiment_id} {camera_pos}: {e}")
    return processed_files