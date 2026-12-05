import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from streaming.dictionary import redis_snapshot, seed_snapshot


@unittest.skipUnless(os.environ.get("SE363_REDIS_INTEGRATION") == "1", "opt-in Redis integration")
class RedisIntegrationTests(unittest.TestCase):
    def test_seed_load_version_and_conflict(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / "snapshot.json"
        version = f"integration-{uuid4().hex}"
        document = {"version": version, "teencode": {"ko": "không"}, "phrases": [{"id": "x", "text": "demo"}]}
        path.write_text(json.dumps(document), encoding="utf-8")
        self.assertEqual(seed_snapshot(path), version)
        self.assertEqual(seed_snapshot(path), version)
        self.assertEqual(redis_snapshot(version).replacements, {"ko": "không"})
        document["teencode"]["ko"] = "chưa"
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "different contents"):
            seed_snapshot(path)
        with self.assertRaisesRegex(ValueError, "not found"):
            redis_snapshot(f"missing-{uuid4().hex}")

    def test_unavailable_redis_does_not_leak_url(self):
        with patch.dict(os.environ, {"VIETREGGUARD_REDIS_URL": "not-a-redis-url"}):
            with self.assertRaisesRegex(RuntimeError, "^Redis dictionary is unavailable or configuration is invalid$"):
                redis_snapshot("v1")

    def test_refused_connection_reports_unavailable_snapshot(self):
        with socket.socket() as reserved_port:
            reserved_port.bind(("127.0.0.1", 0))
            port = reserved_port.getsockname()[1]
            with patch.dict(os.environ, {"VIETREGGUARD_REDIS_URL": f"redis://127.0.0.1:{port}/0"}):
                with self.assertRaisesRegex(RuntimeError, "^Redis dictionary is unavailable or configuration is invalid$"):
                    redis_snapshot("v1")
