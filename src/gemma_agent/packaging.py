"""Deterministic archives with separate provenance manifests."""

import json
import os
from pathlib import Path
import tempfile
import zipfile

from .config import MAX_SIZE, file_digest, validate


def build(source, output, *, official=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source):
        raise ValueError("Build output must be outside the submission directory")
    metadata = validate(source)
    if official:
        from .official import validate_official
        validate_official(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(suffix=".zip", dir=output.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name in metadata["files"]:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                if file_digest(source / name) != metadata["files"][name]:
                    raise ValueError(f"Source changed during build: {name}")
                with (source / name).open("rb") as stream, archive.open(info, "w") as member:
                    while chunk := stream.read(1024**2):
                        member.write(chunk)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() or sum(i.file_size for i in archive.infolist()) >= MAX_SIZE:
                raise ValueError("Invalid or oversized submission archive")
        metadata.update(archive_sha256=file_digest(temporary),
                        official_validated=official, format_version=1)
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    manifest = output.with_suffix(".manifest.json")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
