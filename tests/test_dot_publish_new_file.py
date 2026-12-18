"""The fallback retains the original no-replace publication contract."""
import errno
import sys
from unittest.mock import patch

import pytest
import bundle

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux no-replace API")
def test_fallback_refuses_to_replace_existing_output(tmp_path):
    staged = tmp_path / "staged"
    staged.write_bytes(b"new")
    destination = tmp_path / "published"
    destination.write_bytes(b"original")
    with patch.object(bundle.os, "link", side_effect=OSError(errno.EPERM, "no hardlinks")):
        with pytest.raises(FileExistsError):
            bundle.publish_new_file(staged, destination)
    assert destination.read_bytes() == b"original"
    assert staged.read_bytes() == b"new"
