#!/usr/bin/env python3
"""Build the files Unmanic downloads: python3 build.py OWNER/REPOSITORY [branch]"""
import json
import pathlib
import shutil
import sys
import zipfile

if len(sys.argv) < 2 or sys.argv[1].count("/") != 1:
    sys.exit(__doc__)
root = pathlib.Path(__file__).resolve().parent
branch = sys.argv[2] if len(sys.argv) > 2 else "main"
base = "https://raw.githubusercontent.com/{}/{}/".format(sys.argv[1], branch)

plugins = []
for source in sorted(p.parent for p in (root / "source").glob("*/info.json")):
    info = json.loads((source / "info.json").read_text(encoding="utf-8"))
    target = root / info["id"]
    target.mkdir(exist_ok=True)
    package = target / "{}-{}.zip".format(info["id"], info["version"])
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(source.rglob("*")):
            if path.is_file() and not {"__pycache__", "site-packages"} & set(path.parts):
                z.write(path, path.relative_to(source))
    shutil.copy(source / "changelog.md", target / "changelog.md")
    plugins.append(info)
    print("Built", package.relative_to(root))

(root / "repo.json").write_text(json.dumps({
    "repo": {"id": "repository.captain_caption", "name": "Captain Caption", "icon": "",
             "repo_data_directory": base, "repo_data_url": base + "repo.json"},
    "plugins": plugins,
}, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
print("Add this URL in Unmanic:", base + "repo.json")
