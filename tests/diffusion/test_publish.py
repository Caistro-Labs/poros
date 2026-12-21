"""Publishing a finished sample: a hard link where the filesystem has them, an exclusive copy
where it does not (exFAT, FAT, some network shares); an existing output is never replaced."""

import errno
from unittest import mock

import pytest

from poros.diffusion.publish import publish


def test_link_copy_and_refusal(tmp_path):
    src = tmp_path / "rendered.png"
    src.write_bytes(b"\x89PNG" + b"x" * 4096)
    publish(src, tmp_path / "linked.png")
    assert (tmp_path / "linked.png").read_bytes() == src.read_bytes()
    with mock.patch("os.link", side_effect=OSError(errno.EPERM, "no hard links")):
        publish(src, tmp_path / "copied.png")
        with pytest.raises(FileExistsError):
            publish(src, tmp_path / "copied.png")
    assert (tmp_path / "copied.png").read_bytes() == src.read_bytes()
    with pytest.raises(FileExistsError):
        publish(src, tmp_path / "linked.png")
