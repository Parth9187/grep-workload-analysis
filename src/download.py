"""Download and validate the pinned agent trajectory archive."""

import gzip
import shutil
import tarfile
import tempfile
import urllib.request
import zlib
from pathlib import Path

REPOSITORY = "Xiaoyue0808/deepseek-swebench-trajectories"
COMMIT_SHA = "9c99bef17da2eb89912218fc384f744e2f1cd129"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOAD_URL = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{COMMIT_SHA}"


def is_valid_archive(path: Path) -> bool:
    """Check gzip integrity, Git revision, and the expected config file."""
    root = f"{REPOSITORY.split('/')[-1]}-{COMMIT_SHA}"
    config = f"{root}/configs/instances-100.txt"
    try:
        with gzip.open(path, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                if archive.pax_headers.get("comment") != COMMIT_SHA:
                    return False
                found_config = False
                for member in archive:
                    if member.name == config and member.isfile():
                        found_config = True
            # Tar can end before gzip verifies its checksum and length.
            while stream.read(1024 * 1024):
                pass
            return found_config
    except (FileNotFoundError, gzip.BadGzipFile, tarfile.TarError, EOFError, zlib.error):
        return False


def download_agent_data() -> Path:
    """Reuse a valid archive or atomically install a validated download."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = DATA_DIR / "agent.tar.gz"
    if is_valid_archive(destination):
        print(f"Using cached archive: {destination}")
        return destination

    output = tempfile.NamedTemporaryFile(dir=DATA_DIR, suffix=".part", delete=False)
    temporary_path = Path(output.name)
    try:
        with output, urllib.request.urlopen(DOWNLOAD_URL, timeout=60) as response:
            shutil.copyfileobj(response, output)
        if not is_valid_archive(temporary_path):
            raise ValueError(f"Invalid trajectory archive from {DOWNLOAD_URL}")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Downloaded archive: {destination}")
    return destination


if __name__ == "__main__":
    download_agent_data()
