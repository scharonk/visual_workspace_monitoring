# seafile_loader.py
import requests
from pathlib import Path
from tqdm import tqdm

SEAFILE_BASE = "https://seafile.cloud.uni-hannover.de"
SEAFILE_TOKEN = "514fcf9edd77e93f3db01c071b686cf99dcbb5b8"   # or generate from user/pass
REPO_ID       = "357f9ada-17cd-47e3-b649-d57d6ad33c74"
REMOTE_PATH   = "/dataset"              # path inside the repo

HEADERS = {"Authorization": f"Token {SEAFILE_TOKEN}"}

def _list_dir(remote_dir: str):
    """List entries in a Seafile directory."""
    url = f"{SEAFILE_BASE}/api2/repos/{REPO_ID}/dir/"
    resp = requests.get(url, headers=HEADERS, params={"p": remote_dir})
    resp.raise_for_status()
    return resp.json()   # list of dicts with 'type', 'name'

def _download_file(remote_path: str, local_path: Path):
    """Download a single file from Seafile."""
    # Step 1: get a one-time download link
    url = f"{SEAFILE_BASE}/api2/repos/{REPO_ID}/file/"
    resp = requests.get(url, headers=HEADERS, params={"p": remote_path})
    resp.raise_for_status()
    download_url = resp.json()      # returns the URL as a plain string

    # Step 2: stream-download the file
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(download_url, stream=True) as r:
        r.raise_for_status()
        with local_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)

def _sync_dir(remote_dir: str, local_root: Path):
    """Recursively mirror a Seafile directory to local_root."""
    for entry in tqdm(_list_dir(remote_dir)):
        remote_entry = f"{remote_dir}/{entry['name']}"
        local_entry  = local_root / entry["name"]
        if entry["type"] == "dir":
            _sync_dir(remote_entry, local_entry)
        else:
            if not local_entry.exists():   # skip already-downloaded files
                # print(f"  Downloading {remote_entry}")
                _download_file(remote_entry, local_entry)

def ensure_dataset(local_root: Path, remote_path: str = REMOTE_PATH, force: bool = False):
    """
    Download the dataset from Seafile if it is not already present locally.
    Set force=True to always re-sync regardless of local state.
    """
    if local_root.exists() and any(local_root.rglob("*")) and not force:
        print(f"Dataset already present at {local_root}, skipping download.")
        return
    print(f"Syncing dataset from Seafile: {remote_path} → {local_root}")
    _sync_dir(remote_path, local_root)
    print("Seafile sync complete.")
    
if __name__ == "__main__":
    ensure_dataset(Path("dataset"))