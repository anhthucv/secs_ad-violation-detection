import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streaming.s3a import minio_settings, validate_output


class MinioSettingsTests(unittest.TestCase):
    def test_destination_requires_bucket_and_prefix(self):
        self.assertEqual(validate_output("s3a://bucket/candidates/"), "s3a://bucket/candidates")
        for value in ("s3a://bucket/", "s3a://bucket/../out", "s3a://bucket/%2e%2e/out",
                      "s3a://user@bucket/prefix", "s3a://bucket/x?y=z"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_output(value)

    def test_missing_credentials_and_credential_in_url(self):
        with patch.dict(os.environ, {"VIETREGGUARD_MINIO_ENDPOINT": "http://localhost:9000"}, clear=True):
            with self.assertRaisesRegex(ValueError, "required for MinIO"):
                minio_settings()
        with patch.dict(os.environ, {"VIETREGGUARD_MINIO_ENDPOINT": "http://user:secret@localhost:9000"}, clear=True):
            with self.assertRaisesRegex(ValueError, "without credentials"):
                minio_settings()
        with patch.dict(os.environ, {"VIETREGGUARD_MINIO_ENDPOINT": "http://localhost:invalid"}, clear=True):
            with self.assertRaisesRegex(ValueError, "invalid port"):
                minio_settings()

    def test_connector_settings_omit_secrets(self):
        with patch.dict(os.environ, {"VIETREGGUARD_MINIO_ENDPOINT": "http://localhost:9000/",
                                     "AWS_ACCESS_KEY_ID": "test-id", "AWS_SECRET_ACCESS_KEY": "test-secret"}, clear=True):
            settings = minio_settings()
        self.assertEqual(settings["fs.s3a.path.style.access"], "true")
        self.assertEqual(settings["fs.s3a.connection.ssl.enabled"], "false")
        self.assertEqual(settings["fs.s3a.endpoint"], "http://localhost:9000")
        self.assertNotIn("test-secret", str(settings))


@unittest.skipUnless(importlib.util.find_spec("pyspark"), "install streaming/requirements.txt")
class CheckpointContractTests(unittest.TestCase):
    def test_old_checkpoint_output_and_config_mismatch(self):
        from streaming.pipeline import checkpoint_contract

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old = root / "old"
        old.mkdir()
        (old / "metadata").touch()
        with self.assertRaisesRegex(ValueError, "new enriched"):
            with checkpoint_contract(old, {}, lambda: False):
                pass
        with self.assertRaisesRegex(ValueError, "new enriched"):
            with checkpoint_contract(root / "conflict", {}, lambda: True):
                pass
        checkpoint = root / "new"
        config = {"topic": "test"}
        with checkpoint_contract(checkpoint, config, lambda: False):
            pass
        with self.assertRaisesRegex(ValueError, "differs"):
            with checkpoint_contract(checkpoint, {"topic": "other"}, lambda: False):
                pass
        (checkpoint / "commits").mkdir()
        (checkpoint / "commits" / "0").touch()
        with self.assertRaisesRegex(ValueError, "committed checkpoint output is missing"):
            with checkpoint_contract(checkpoint, config, lambda: False):
                pass

    def test_local_output_lock_and_stale_sink_batch(self):
        from streaming.pipeline import checkpoint_contract, latest_batch

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        output = root / "output"
        checkpoint = root / "checkpoint"
        config = {"output": str(output)}
        with checkpoint_contract(checkpoint, config, output.exists, local_output=output):
            with self.assertRaisesRegex(ValueError, "output is already in use"):
                with checkpoint_contract(root / "other", config, output.exists, local_output=output):
                    pass
        output.mkdir()
        (checkpoint / "commits").mkdir()
        (checkpoint / "commits" / "4").touch()
        with self.assertRaisesRegex(ValueError, "metadata is behind"):
            with checkpoint_contract(checkpoint, config, output.exists, lambda: latest_batch(["3", ".4.crc"])):
                pass
        with checkpoint_contract(checkpoint, config, output.exists, lambda: latest_batch(["4.compact", ".4.crc"])):
            pass
