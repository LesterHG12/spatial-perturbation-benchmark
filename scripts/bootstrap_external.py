"""Clone and verify the upstream versions used by the experiment."""
import json
from pathlib import Path
import subprocess


def main():
    for name, entry in json.loads(Path("external-lock.json").read_text()).items():
        path = Path("external") / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            subprocess.run(["git", "clone", "--no-checkout", entry["url"], str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", entry["rev"]], check=True)
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != entry["rev"]:
            raise ValueError(f"{path} is at {actual}. Expected {entry['rev']}.")
        print(f"{path}: {actual}")


if __name__ == "__main__":
    main()
