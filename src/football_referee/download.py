from __future__ import annotations

import os
import zipfile
from pathlib import Path

from .dataset import load_split_samples


def download_dataset(config: dict, password: str | None = None) -> None:
    data_root = Path(config["data"]["root"]).expanduser().resolve()
    if "original_studio" in {part.casefold() for part in data_root.parts}:
        raise ValueError("Refusing to download into an original_studio path; use a separate destination and config")

    try:
        from SoccerNet.Downloader import SoccerNetDownloader
    except ImportError as error:
        raise RuntimeError("Install the data extra with 'uv sync --extra data'") from error

    password = password or os.environ.get("SOCCERNET_PASSWORD")
    if not password:
        raise ValueError("Provide --password or set SOCCERNET_PASSWORD")

    data_root.parent.mkdir(parents=True, exist_ok=True)
    downloader = SoccerNetDownloader(LocalDirectory=str(data_root.parent))
    downloader.downloadDataTask(task="mvfouls", split=["train", "valid", "test"], password=password)

    for archive in data_root.glob("*.zip"):
        destination = data_root / archive.stem.lower()
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zip_file:
            for member in zip_file.infolist():
                member_path = (destination / member.filename).resolve()
                if destination.resolve() not in member_path.parents and member_path != destination.resolve():
                    raise ValueError(f"Unsafe archive member: {member.filename}")
            zip_file.extractall(destination)
        archive.unlink()

    for split in ("train", "valid", "test"):
        _, stats = load_split_samples(data_root, split)
        print(f"{split}: {stats}")
