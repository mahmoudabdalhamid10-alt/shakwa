#!/usr/bin/env python3
"""Download the DDXPlus dataset (English variant) from figshare.

Usage:  python scripts/download_data.py [--dest data/raw]

Files come from figshare article 22687585 "DDXPlus Dataset (English)"
(doi:10.6084/m9.figshare.22687585), released under CC-BY 4.0 by the DDXPlus
authors.  No account or API key is needed.
"""
import argparse, os, sys, urllib.request, zipfile

FILES = {
    # name: (figshare file id, expected size in bytes, is_zip)
    "release_evidences.json":        (40278013,   120263, False),
    "release_conditions.json":       (62561569,    20889, False),
    "release_train_patients.zip":    (40278019, 140923730, True),
    "release_validate_patients.zip": (40278022,  18706053, True),
    "release_test_patients.zip":     (40278016,  18986243, True),
}
URL = "https://ndownloader.figshare.com/files/{fid}"


def fetch(name, fid, size, dest):
    path = os.path.join(dest, name)
    if os.path.exists(path) and os.path.getsize(path) == size:
        print(f"  {name}: already present")
        return path
    print(f"  {name}: downloading {size/1e6:.1f} MB")
    tmp = path + ".part"
    with urllib.request.urlopen(URL.format(fid=fid), timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = os.path.getsize(tmp)
    if got != size:
        sys.exit(f"  {name}: size mismatch ({got} != {size}); try again")
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join("data", "raw"))
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    print("DDXPlus (English), figshare 22687585, CC-BY 4.0")
    for name, (fid, size, is_zip) in FILES.items():
        path = fetch(name, fid, size, args.dest)
        if is_zip:
            out = path[:-4]          # release_train_patients.csv
            want = zipfile.ZipFile(path).getinfo(zipfile.ZipFile(path).namelist()[0]).file_size
            # a partial extraction from an interrupted run must not be kept:
            # it silently shrinks the split instead of failing loudly
            if not (os.path.exists(out) and os.path.getsize(out) == want):
                print(f"  {name}: unzipping -> {out}")
                with zipfile.ZipFile(path) as z:
                    z.extractall(args.dest)
                    member = z.namelist()[0]
                    extracted = os.path.join(args.dest, member)
                    if extracted != out:
                        os.replace(extracted, out)
    print("done ->", args.dest)


if __name__ == "__main__":
    main()
