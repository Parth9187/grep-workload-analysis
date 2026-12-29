"""Download and validate pinned GitHub archives."""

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
URL_TEMPLATE = "https://codeload.github.com/{repo}/tar.gz/{revision}"
DOWNLOAD_URL = URL_TEMPLATE.format(repo=REPOSITORY, revision=COMMIT_SHA)


def is_valid_archive(path: Path) -> bool:
    """Check gzip integrity, Git revision, and the expected config file."""
    root = f"{REPOSITORY.split('/')[-1]}-{COMMIT_SHA}"
    return _valid_archive(path, root, COMMIT_SHA, "configs/instances-100.txt")


def _valid_archive(path: Path, root: str, revision: str, required: str | None) -> bool:
    """Check Git metadata, repository directory, regular files and gzip integrity."""
    try:
        with gzip.open(path, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                if archive.pax_headers.get("comment") != revision:
                    return False
                found_file = False
                for member in archive:
                    if member.name != root and not member.name.startswith(root + "/"):
                        return False
                    if member.isfile() and (required is None or member.name == f"{root}/{required}"):
                        found_file = True
            # Tar can end before gzip verifies its checksum and length.
            while stream.read(1024 * 1024):
                pass
            return found_file
    except (FileNotFoundError, gzip.BadGzipFile, tarfile.TarError, EOFError, zlib.error):
        return False


def download_agent_data() -> Path:
    """Reuse a valid archive or atomically install a validated download."""
    return download_archive(REPOSITORY, COMMIT_SHA, DATA_DIR / "agent.tar.gz",
                            required="configs/instances-100.txt")


def download_archive(repo: str, revision: str, destination: Path,
                     required: str | None = None) -> Path:
    """Cache a pinned codeload archive, optionally requiring one specific file."""
    url = URL_TEMPLATE.format(repo=repo, revision=revision)
    root = f"{repo.split('/')[-1]}-{revision}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _valid_archive(destination, root, revision, required):
        print(f"Using cached archive: {destination}")
        return destination

    output = tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False)
    temporary_path = Path(output.name)
    try:
        with output, urllib.request.urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, output)
        if not _valid_archive(temporary_path, root, revision, required):
            raise ValueError(f"Invalid repository archive from {url}")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Downloaded archive: {destination}")
    return destination


if __name__ == "__main__":
    download_agent_data()
