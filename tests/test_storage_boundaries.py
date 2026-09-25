from pathlib import Path
from unittest.mock import Mock

import pytest

from normarag.config import Settings
from normarag.ingestion.storage import LocalRawStore, MinioRawStore


@pytest.mark.parametrize(
    ("source", "suffix"),
    [
        ("../outside", ".xml"),
        ("/tmp", ".xml"),
        ("boe", "/../../outside.xml"),
        ("boe", ""),
    ],
)
def test_raw_stores_reject_unsafe_components_before_writing(tmp_path, source, suffix):
    remote = Mock()
    stores = [LocalRawStore(tmp_path), MinioRawStore(Settings(), client=remote)]
    for store in stores:
        with pytest.raises(ValueError):
            store.save(source, "document", b"content", suffix)
    remote.put_object.assert_not_called()
    assert not (tmp_path / "raw").exists()


def test_local_store_cannot_follow_symlink_outside_raw_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "boe").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        LocalRawStore(tmp_path).save("boe", "document", b"content")
    assert list(outside.iterdir()) == []


def test_arxiv_identifiers_keep_existing_normalized_path(tmp_path):
    path = LocalRawStore(tmp_path).save("arxiv", "hep-th/12345", b"pdf", ".pdf")
    assert Path(path).name == "hep-th_12345.pdf"
    assert Path(path).read_bytes() == b"pdf"
