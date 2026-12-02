#!/usr/bin/env python3
"""Download two pinned NVIDIA-hosted Gaussian scenes using Python's stdlib.

No dependencies; Python 3.9+. Assets are written under target/, never to git.
See docs/splat-scenes.md for attribution and the upstream license discrepancy.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import shutil
import ssl
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile


SOURCE = "https://github.com/nvpro-samples/vk_gaussian_splatting/blob/main/docs/datasets.md"
LICENSE_NOTE = (
    "NVIDIA's dataset page declares CC BY-SA 4.0; the license HTML bundled in "
    "this pinned archive declares CC BY 4.0. Both declarations are retained "
    "without resolving this upstream discrepancy."
)
SCENES = {
    "flowers": {
        "title": "3D Gaussian model of a bouquet of flowers",
        "author": "Jean-Eudes Marvie",
        "author_url": "https://jmarvie.com/",
        "archive_url": "https://developer.download.nvidia.com/ProGraphics/nvpro-samples/flowers_1.zip",
        "archive_bytes": 125568178,
        "archive_sha256": "f93c67e5c750e27e65aff88cb3ff26c61be2805178b9f643cb519b2b49178726",
        "ply_member": "flowers_1/flowers_1.ply",
        "ply_bytes": 139619083,
        "ply_sha256": "3641192d70d598894f4d6ad92e0890b4a7336b43aa6af47bd35842c3e2ee8765",
        "splats": 562974,
        "license_member": "flowers_1/license_cc_by_4.0.html",
    },
    "fountain": {
        "title": "3D Gaussian model of a place with a fountain in France",
        "author": "3ds-scan (Christian Rochner)",
        "author_url": "https://3ds-scan.de/",
        "archive_url": "https://developer.download.nvidia.com/ProGraphics/nvpro-samples/fountain_place.zip",
        "archive_bytes": 679744906,
        "archive_sha256": "250c82ac5d44cf3c2bd2ceb40fd609587ab5620e97da5d980ee183631932ab90",
        "ply_member": "fountain_place/fountain_place.ply",
        "ply_bytes": 744001532,
        "ply_sha256": "dabd13a2ab23ee408dd510f09a02b82592205691e6bdb631dfac1b7694d06563",
        "splats": 3000000,
        "license_member": "fountain_place/license.html",
    },
}
CHUNK = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name, spec, destination):
    """Bounded streaming, validated Range resumption, and atomic completion."""
    context = ssl.create_default_context()
    # python.org macOS installers may not populate their private CA directory.
    # Add the OS trust bundle while keeping hostname/certificate checks enabled.
    system_ca = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and system_ca.is_file():
        context.load_verify_locations(cafile=system_ca)
    partial = destination.with_suffix(".zip.part")
    if destination.exists():
        candidate = destination
    else:
        for attempt in range(3):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == spec["archive_bytes"]:
                break
            if offset > spec["archive_bytes"]:
                raise ValueError(f"oversized partial download: remove {partial} to retry")
            headers = {"User-Agent": "kiss3d-splat-scenes/1", "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                request = urllib.request.Request(spec["archive_url"], headers=headers)
                with urllib.request.urlopen(request, context=context, timeout=30) as response:
                    if response.status == 206:
                        expected = f"bytes {offset}-{spec['archive_bytes'] - 1}/{spec['archive_bytes']}"
                        if response.headers.get("Content-Range") != expected:
                            raise ValueError("server returned an unexpected byte range")
                    elif response.status == 200:
                        offset = 0  # Server declined Range; restart, never append twice.
                    else:
                        raise ValueError(f"unexpected HTTP status {response.status}")
                    total = offset
                    last_report = 0.0
                    with partial.open("ab" if offset else "wb") as output:
                        while True:
                            block = response.read(CHUNK)
                            if not block:
                                break
                            total += len(block)
                            if total > spec["archive_bytes"]:
                                raise ValueError("download exceeded its pinned size")
                            output.write(block)
                            now = time.monotonic()
                            if now - last_report >= 2:
                                print(f"{name}: {total / spec['archive_bytes']:.0%} downloaded", flush=True)
                                last_report = now
                    if total != spec["archive_bytes"]:
                        raise OSError(f"incomplete download: {total} bytes")
                break
            except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
                if attempt == 2:
                    raise
                print(f"{name}: retrying interrupted download ({error})", flush=True)
                time.sleep(2 ** attempt)
        candidate = partial
    if candidate.stat().st_size != spec["archive_bytes"] or sha256(candidate) != spec["archive_sha256"]:
        raise ValueError(f"archive size/SHA-256 mismatch: remove {candidate} to retry")
    if candidate != destination:
        os.replace(candidate, destination)


def extract_member(archive, member, destination, limit, exact_size=None):
    """Never use archive paths as filesystem paths; only two pinned members."""
    info = archive.getinfo(member)
    if info.is_dir() or info.flag_bits & 1 or info.file_size > limit:
        raise ValueError(f"invalid, encrypted, or oversized archive member: {member}")
    if exact_size is not None and info.file_size != exact_size:
        raise ValueError(f"unexpected extracted size for {member}")
    digest = hashlib.sha256()
    total = 0
    with archive.open(info) as source, destination.open("xb") as output:
        for block in iter(lambda: source.read(CHUNK), b""):
            total += len(block)
            if total > limit:
                raise ValueError("archive member exceeded its extraction limit")
            output.write(block)
            digest.update(block)
    # Reading to EOF also verifies zipfile's CRC.
    if total != info.file_size:
        raise ValueError("truncated archive member")
    return digest.hexdigest()


def inspect_ply(path, expected_count):
    """Inspect the pinned float-only 3DGS schema without loading it into RAM.

    Bounds describe Gaussian means, not full covariance support. Core bounds
    use a deterministic sample of <=100,000 means with peak alpha > 0.05.
    """
    properties = []
    count = None
    encoding = None
    with path.open("rb") as source:
        if source.readline() != b"ply\n":
            raise ValueError("invalid PLY magic")
        while source.tell() < CHUNK:
            line = source.readline(4096).decode("ascii").strip()
            words = line.split()
            if not words:
                raise ValueError("truncated PLY header")
            if words[0] == "format":
                encoding = words[1:]
            elif words[0] == "element":
                if words[1] != "vertex" or count is not None:
                    raise ValueError("expected a single vertex element")
                count = int(words[2])
            elif words[0] == "property":
                if len(words) != 3 or words[1] != "float":
                    raise ValueError("expected scalar float properties")
                properties.append(words[2])
            elif words[0] == "end_header":
                break
        else:
            raise ValueError("PLY header exceeds 1 MiB")
        expected_properties = (
            ["x", "y", "z", "nx", "ny", "nz"]
            + [f"f_dc_{i}" for i in range(3)]
            + [f"f_rest_{i}" for i in range(45)]
            + ["opacity"]
            + [f"scale_{i}" for i in range(3)]
            + [f"rot_{i}" for i in range(4)]
        )
        if encoding != ["binary_little_endian", "1.0"] or properties != expected_properties or count != expected_count:
            raise ValueError("PLY does not match the pinned 3DGS schema/count")
        stride = len(properties) * 4
        if source.tell() + count * stride != path.stat().st_size:
            raise ValueError("PLY payload size does not match header")
        # Read only xyz and opacity while advancing one complete vertex.
        record = struct.Struct("<fff204xf28x")
        assert record.size == stride
        low = [math.inf] * 3
        high = [-math.inf] * 3
        sample = [[], [], []]
        step = max(1, math.ceil(count / 100000))
        alpha_threshold = math.log(0.05 / 0.95)
        index = 0
        for block in iter(lambda: source.read(stride * 4096), b""):
            for x, y, z, opacity in record.iter_unpack(block):
                xyz = (x, y, z)
                if not all(math.isfinite(v) for v in (*xyz, opacity)):
                    raise ValueError(f"nonfinite position/opacity at vertex {index}")
                for axis, value in enumerate(xyz):
                    low[axis] = min(low[axis], value)
                    high[axis] = max(high[axis], value)
                    if index % step == 0 and opacity > alpha_threshold:
                        sample[axis].append(value)
                index += 1
    if not sample[0]:
        raise ValueError("no visible means available for framing statistics")
    for axis in sample:
        axis.sort()
    return {
        "splats": count,
        "sh_degree": 3,
        "vertex_stride_bytes": stride,
        "mean_bounds": {"min": low, "max": high},
        "core_mean_bounds": {
            "min": [axis[int(0.05 * (len(axis) - 1))] for axis in sample],
            "max": [axis[int(0.95 * (len(axis) - 1))] for axis in sample],
            "percentiles": [5, 95],
            "peak_alpha_min": 0.05,
            "sample_stride": step,
            "sample_count": len(sample[0]),
        },
        "camera_metadata": None,
        "coordinate_convention": "No camera, up-axis, or metric-unit metadata is supplied in the archive.",
    }


def install(name, root):
    spec = SCENES[name]
    destination = root / name
    if destination.exists():
        manifest = destination / "source.json"
        if manifest.is_file():
            saved = json.loads(manifest.read_text())
            ply = destination / "scene.ply"
            license_path = destination / "license.html"
            if (
                saved.get("archive_sha256") == spec["archive_sha256"]
                and ply.is_file()
                and ply.stat().st_size == spec["ply_bytes"]
                and sha256(ply) == spec["ply_sha256"]
                and license_path.is_file()
                and sha256(license_path) == saved.get("license_sha256")
            ):
                print(f"{name}: existing scene verified ({spec['splats']:,} splats)", flush=True)
                return
        raise FileExistsError(f"refusing to replace {destination}; move/remove it before retrying")
    archive_path = root / f"{name}.zip"
    download(name, spec, archive_path)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=root))
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [entry.filename for entry in archive.infolist()]
            if len(members) != len(set(members)):
                raise ValueError("duplicate archive member names")
            print(f"{name}: archive contains {members}", flush=True)
            ply_hash = extract_member(archive, spec["ply_member"], staging / "scene.ply", spec["ply_bytes"], spec["ply_bytes"])
            license_hash = extract_member(archive, spec["license_member"], staging / "license.html", CHUNK)
        if ply_hash != spec["ply_sha256"]:
            raise ValueError("extracted PLY SHA-256 mismatch")
        stats = inspect_ply(staging / "scene.ply", spec["splats"])
        metadata = {
            **spec,
            **stats,
            "source_page": SOURCE,
            "source_page_license": "CC BY-SA 4.0",
            "source_page_license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "archive_license": "CC BY 4.0",
            "archive_license_url": "https://creativecommons.org/licenses/by/4.0/",
            "license_note": LICENSE_NOTE,
            "archive_members": members,
            "ply_sha256": ply_hash,
            "license_sha256": license_hash,
            "asset_modifications": "None; the PLY is extracted byte-for-byte and renamed scene.ply.",
        }
        (staging / "source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
        # Publish only after checks, CRC, PLY validation, and metadata all succeed.
        staging.rename(destination)
        archive_path.unlink()
        print(f"{name}: ready at {destination / 'scene.ply'} ({stats['splats']:,} splats)", flush=True)
        print(f"{name}: core bounds {stats['core_mean_bounds']}", flush=True)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*", choices=tuple(SCENES), help="default: both scenes")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "target" / "splat-scenes")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for name in args.scenes or SCENES:
            install(name, args.output)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Scene download failed: {error}\n")


if __name__ == "__main__":
    main()
