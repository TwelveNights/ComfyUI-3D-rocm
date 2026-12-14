import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import model_store


class ModelTests(TestCase):
    def test_extra_path_offline_and_resume(self):
        with TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "primary", Path(tmp) / "extra"
            for root in [first, second]:
                (root / "foo").mkdir(parents=True)
                (root / "foo" / "config").write_bytes(b"abc")
            weights = second / "foo" / "weights"
            weights.write_bytes(b"data")
            spec = dict(repo="example/foo", revision="main", files={"weights": 4, "config": 3})
            with (
                mock.patch.dict(model_store.MODELS, foo=spec),
                mock.patch.object(model_store, "roots", return_value=[first, second]),
                mock.patch("huggingface_hub.try_to_load_from_cache", return_value=None),
                mock.patch("huggingface_hub.hf_hub_download") as download,
                mock.patch.dict(os.environ, HF_HUB_OFFLINE="1"),
            ):
                self.assertEqual(model_store.model_directory("category", "foo"), str(second / "foo"))
                weights.write_bytes(b"x")
                with self.assertRaisesRegex(FileNotFoundError, "weights"):
                    model_store.model_directory("category", "foo")
                download.assert_not_called()
                (first / "foo" / "config").unlink()
                os.environ["HF_HUB_OFFLINE"] = "0"
                download.side_effect = lambda **kwargs: weights.write_bytes(b"data")
                self.assertEqual(model_store.model_directory("category", "foo"), str(second / "foo"))
                self.assertEqual(download.call_count, 1)
                self.assertTrue(download.call_args.kwargs["force_download"])
