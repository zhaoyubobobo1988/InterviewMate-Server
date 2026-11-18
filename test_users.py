import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from users import read_users, UserRegistry


class UserRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "registry.json"

    def command(self, *args):
        return subprocess.run([sys.executable, str(Path(__file__).with_name("users.py")), "--registry", str(self.path), *args], capture_output=True, text=True, check=True)

    def test_issue_refresh_disable_and_no_plaintext_logging(self):
        credential = self.root / "private/alice.json"
        completed = self.command("add", "alice", "--credential-file", str(credential))
        token = json.loads(credential.read_text())["api_key"]
        self.assertNotIn(token, completed.stdout + completed.stderr)
        self.assertNotIn(token, self.path.read_text())
        registry = UserRegistry(self.path)
        digest = hashlib.sha256(token.encode()).hexdigest()
        self.assertEqual(registry.keys[digest], "alice")
        self.command("disable", "alice")
        registry.refresh()
        self.assertNotIn(digest, registry.keys)

    def test_invalid_registry_fails_instead_of_keeping_old_access(self):
        self.path.write_text('{"users": []}')
        registry = UserRegistry(self.path)
        self.path.write_text('{"users": [{"user_id": "bad"}]}')
        with self.assertRaises(ValueError):
            registry.refresh()

    def test_duplicate_hashes_are_rejected(self):
        entry = {"user_id": "a", "key_sha256": "a" * 64, "enabled": True}
        self.path.write_text(json.dumps({"users": [entry, {**entry, "user_id": "b"}]}))
        with self.assertRaises(ValueError):
            read_users(self.path)


if __name__ == "__main__":
    unittest.main()
