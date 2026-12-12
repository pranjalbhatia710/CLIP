import hashlib
from io import BytesIO
from unittest.mock import patch

import pytest

from clip.clip import _download


WEIGHTS = b"weights" * 3000
URL = f"https://example.invalid/{hashlib.sha256(WEIGHTS).hexdigest()}/model.pt"


class Response(BytesIO):
    def info(self):
        return {"Content-Length": str(len(self.getvalue()))}


def test_download_publishes_only_after_verification(tmp_path):
    target = tmp_path / "model.pt"

    class ObservedResponse(Response):
        def read(self, size):
            assert not target.exists()
            return super().read(size)

    with patch("urllib.request.urlopen", return_value=ObservedResponse(WEIGHTS)):
        assert _download(URL, str(tmp_path)) == str(target)
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == WEIGHTS


def test_interrupted_download_leaves_no_partial_checkpoint(tmp_path):
    class InterruptedResponse(Response):
        def read(self, size):
            if self.tell():
                raise OSError("interrupted")
            return super().read(size)

    with patch("urllib.request.urlopen", return_value=InterruptedResponse(WEIGHTS)):
        with pytest.raises(OSError, match="interrupted"):
            _download(URL, str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_bad_download_preserves_previous_cache_entry(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"previous")
    with patch("urllib.request.urlopen", return_value=Response(b"corrupt")):
        with pytest.warns(UserWarning, match="checksum"), pytest.raises(RuntimeError, match="checksum"):
            _download(URL, str(tmp_path))
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


def test_concurrent_download_cannot_mask_a_bad_checksum(tmp_path):
    target = tmp_path / "model.pt"

    class RacingResponse(Response):
        def read(self, size):
            if self.tell():
                # A different downloader finishes before this one checks its hash.
                other = tmp_path / "other"
                other.write_bytes(WEIGHTS)
                other.replace(target)
            return super().read(size)

    with patch("urllib.request.urlopen", return_value=RacingResponse(b"corrupt")):
        with pytest.raises(RuntimeError, match="checksum"):
            _download(URL, str(tmp_path))
    assert target.read_bytes() == WEIGHTS
    assert list(tmp_path.iterdir()) == [target]


def test_cache_hit_uses_bounded_reads(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(WEIGHTS)

    class BoundedReader(BytesIO):
        def read(self, size=-1):
            assert size > 0
            return super().read(size)

    reader = BoundedReader(WEIGHTS)
    with patch("clip.clip.open", return_value=reader, create=True), patch("urllib.request.urlopen") as fetch:
        assert _download(URL, str(tmp_path)) == str(target)
    fetch.assert_not_called()
    assert reader.closed
