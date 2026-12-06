#23
import os
import json
import av
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset


# ============================================================
# 1. CLASS DEFINITIONS
# ============================================================

ACTION_CLASSES = [
    "Tackling",
    "Standing tackling",
    "High leg",
    "Holding",
    "Pushing",
    "Elbowing",
    "Challenge",
    "Dive",
]

ACTION_TO_ID = {
    name: i for i, name in enumerate(ACTION_CLASSES)
}


SEVERITY_CLASSES = [
    "No offence",
    "Offence + No card",
    "Offence + Yellow card",
    "Offence + Red card",
]

SEVERITY_TO_ID = {
    name: i for i, name in enumerate(SEVERITY_CLASSES)
}


# ============================================================
# 2. SPLIT DIRECTORY MAPPING
# ============================================================

SPLIT_MAPPING = {
    "train": "train",
    "valid": "valid",
    "validation": "valid",
    "test": "test",
    "chall": "challenge",
    "challenge": "challenge",
}


VIDEO_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
)


# ============================================================
# 3. SEVERITY LABEL EXTRACTION
# ============================================================

def get_severity_label(annotation):

    action = str(
        annotation.get("Action class", "")
    ).strip().lower()

    offence = str(
        annotation.get("Offence", "")
    ).strip().lower()

    severity = str(
        annotation.get("Severity", "")
    ).strip()

    try:
        severity = float(severity)
    except (ValueError, TypeError):
        severity = None

    if offence in ("no offence", "no foul"):
        return "No offence"

    if offence == "offence":

        if severity == 1.0:
            return "Offence + No card"

        if severity == 3.0:
            return "Offence + Yellow card"

        if severity == 5.0:
            return "Offence + Red card"

        if action == "dive":
            return "Offence + Yellow card"

    return None


# ============================================================
# 4. CASE-INSENSITIVE DIRECTORY RESOLUTION
# ============================================================

def find_directory_case_insensitive(parent, name):

    if not os.path.isdir(parent):
        return None

    expected = name.lower()

    for item in os.listdir(parent):

        item_path = os.path.join(parent, item)

        if (
            item.lower() == expected
            and os.path.isdir(item_path)
        ):
            return item_path

    return None


# ============================================================
# 5. FIND VIDEO FILES
# ============================================================

def find_video_files(action_path):

    video_files = []

    for current_root, dirs, files in os.walk(action_path):

        dirs.sort()
        files.sort()

        for filename in files:

            if filename.lower().endswith(VIDEO_EXTENSIONS):

                video_files.append(
                    os.path.join(current_root, filename)
                )

    return video_files


def resolve_annotation_clips(annotation, action_path):

    all_videos = find_video_files(action_path)

    if not all_videos:
        return []

    video_index = {}

    for path in all_videos:

        stem = os.path.splitext(
            os.path.basename(path)
        )[0].lower()

        video_index.setdefault(stem, []).append(path)

    resolved = []

    for clip in annotation.get("Clips", []):

        clip_url = str(clip.get("Url", "")).strip()

        if not clip_url:
            continue

        clip_name = clip_url.replace("\\", "/").split("/")[-1]

        clip_stem = os.path.splitext(clip_name)[0].lower()

        candidates = video_index.get(clip_stem, [])

        if candidates:

            selected = candidates[0]

            if selected not in resolved:
                resolved.append(selected)

    if not resolved:
        resolved = all_videos

    return resolved


# ============================================================
# 6. MULTI-VIEW FOUL DATASET
# ============================================================

class MultiViewFoulDataset(Dataset):

    def __init__(
        self,
        root,
        split,
        frames=16,
        image_size=224,
        views=2
    ):

        self.root = os.path.abspath(root)
        self.split = split
        self.frames = frames
        self.image_size = image_size
        self.views = views

        self.samples = []

        normalized_split = SPLIT_MAPPING.get(
            str(split).strip().lower()
        )

        if normalized_split is None:
            raise ValueError(
                f"Unsupported split: {split}"
            )

        self.is_train = (normalized_split == "train")

        split_path = find_directory_case_insensitive(
            self.root,
            normalized_split
        )

        if split_path is None:
            raise FileNotFoundError(
                f"Split directory not found: "
                f"{os.path.join(self.root, normalized_split)}"
            )

        annotation_path = None

        for filename in os.listdir(split_path):

            if filename.lower() == "annotations.json":

                annotation_path = os.path.join(
                    split_path,
                    filename
                )

                break

        if annotation_path is None:
            raise FileNotFoundError(
                f"annotations.json not found in: {split_path}"
            )

        print("\nLoading dataset split:", normalized_split)
        print("Split directory:", split_path)
        print("Annotation file:", annotation_path)

        with open(annotation_path, "r") as f:
            annotations = json.load(f)

        if "Actions" not in annotations:
            raise ValueError(
                "The annotation JSON does not contain an 'Actions' key."
            )

        actions = annotations["Actions"]

        print("Total annotated actions:", len(actions))

        skipped_action = 0
        skipped_severity = 0
        missing_action_dir = 0
        missing_video = 0

        for action_id, annotation in actions.items():

            action_name = str(
                annotation.get("Action class", "")
            ).strip()

            severity_name = get_severity_label(annotation)

            if action_name not in ACTION_TO_ID:
                skipped_action += 1
                continue

            if severity_name not in SEVERITY_TO_ID:
                skipped_severity += 1
                continue

            action_folder = f"action_{action_id}"

            action_path = find_directory_case_insensitive(
                split_path,
                action_folder
            )

            if action_path is None:
                missing_action_dir += 1
                continue

            clips = resolve_annotation_clips(
                annotation,
                action_path
            )

            if not clips:
                missing_video += 1
                continue

            self.samples.append({
                "action_id": str(action_id),
                "clips": clips[:self.views],
                "action": ACTION_TO_ID[action_name],
                "severity": SEVERITY_TO_ID[severity_name],
            })

        print("\n========== DATASET SUMMARY ==========")
        print("Split:", normalized_split)
        print("Total annotations:", len(actions))
        print("Valid samples:", len(self.samples))
        print("Skipped unknown actions:", skipped_action)
        print("Skipped unknown severity:", skipped_severity)
        print("Missing action directories:", missing_action_dir)
        print("Missing videos:", missing_video)
        print("Action classes:", len(ACTION_CLASSES))
        print("Severity classes:", len(SEVERITY_CLASSES))
        print("Views per sample:", self.views)
        print("Frames per clip:", self.frames)
        print("=====================================\n")

        if not self.samples:
            raise RuntimeError(
                f"No valid samples found in {split_path}. "
                "Check annotations, action classes and video paths."
            )

        self.mean = torch.tensor(
            [0.45, 0.45, 0.45]
        ).view(3, 1, 1, 1)

        self.std = torch.tensor(
            [0.225, 0.225, 0.225]
        ).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.samples)

    def _sample_indices(self, total):
        base = np.linspace(0, total - 1, self.frames)
        if self.is_train and total > self.frames:
            max_jitter = max(1.0, (total - 1) / (2.0 * self.frames))
            jitter = np.random.uniform(-max_jitter, max_jitter, size=self.frames)
            base = np.clip(base + jitter, 0, total - 1)
        return np.sort(base.astype(int))

    def _load_video(self, path):

        frames = []

        try:

            with av.open(path) as container:

                video_stream = container.streams.video[0]

                total = video_stream.frames

                if total and total > 0:

                    indices = self._sample_indices(total)
                    selected = set(indices.tolist())
                    decoded_map = {}

                    for i, frame in enumerate(
                        container.decode(video=0)
                    ):
                        if i in selected:
                            decoded_map[i] = frame.to_ndarray(
                                format="rgb24"
                            )

                    frames = [
                        decoded_map[i]
                        for i in indices
                        if i in decoded_map
                    ]

                else:

                    all_frames = [
                        frame.to_ndarray(
                            format="rgb24"
                        )
                        for frame in container.decode(video=0)
                    ]

                    if not all_frames:
                        raise RuntimeError(
                            f"Empty video: {path}"
                        )

                    indices = self._sample_indices(len(all_frames))

                    frames = [
                        all_frames[i]
                        for i in indices
                    ]

        except Exception as e:

            raise RuntimeError(
                f"Failed to decode video: {path}\n"
                f"Original error: {e}"
            ) from e

        if not frames:
            raise RuntimeError(
                f"No frames decoded from: {path}"
            )

        while len(frames) < self.frames:
            frames.append(frames[-1])

        video = torch.from_numpy(
            np.stack(frames)
        )

        # T,H,W,C -> C,T,H,W
        video = video.permute(
            3, 0, 1, 2
        ).float() / 255.0

        video = F.interpolate(
            video.unsqueeze(0),
            size=(
                self.frames,
                self.image_size,
                self.image_size
            ),
            mode="trilinear",
            align_corners=False
        ).squeeze(0)

        video = (
            video - self.mean
        ) / self.std

        return video

    def __getitem__(self, index):

        sample = self.samples[index]

        videos = []

        for path in sample["clips"]:

            videos.append(
                self._load_video(path)
            )

        while len(videos) < self.views:

            videos.append(
                videos[-1].clone()
            )

        videos = torch.stack(videos)

        severity_label = torch.tensor(
            sample["severity"],
            dtype=torch.long
        )

        action_label = torch.tensor(
            sample["action"],
            dtype=torch.long
        )

        return (
            videos,
            severity_label,
            action_label,
            sample["action_id"]
        )
