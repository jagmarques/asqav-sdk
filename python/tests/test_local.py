"""Tests for the Asqav local queue-and-sync."""

from __future__ import annotations

import json
import os
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


from asqav.local import LocalQueue, local_sign

# === LocalQueue unit tests ===


    # enqueue writes a JSON file in the queue directory.
def test_enqueue_creates_file(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    item_id = queue.enqueue("agent_abc", "api:call", {"model": "gpt-4"})

    filepath = tmp_path / f"{item_id}.json"  # type: ignore[operator]
    assert filepath.exists()

    data = json.loads(filepath.read_text())
    assert data["agent_id"] == "agent_abc"
    assert data["action_type"] == "api:call"
    assert data["context"] == {"model": "gpt-4"}
    assert data["status"] == "pending"
    assert "queued_at" in data


    # enqueue returns a string ID matching the filename.
def test_enqueue_returns_id(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    item_id = queue.enqueue("agent_1", "read:data")

    assert isinstance(item_id, str)
    assert len(item_id) > 0
    # ID should match a file in the directory
    files = list(tmp_path.iterdir())  # type: ignore[union-attr]
    assert len(files) == 1
    assert files[0].stem == item_id


    # list_pending returns items sorted by queued_at ascending.
def test_list_pending_sorted(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))

    id1 = queue.enqueue("agent_1", "action_a")
    time.sleep(0.01)
    id2 = queue.enqueue("agent_2", "action_b")
    time.sleep(0.01)
    id3 = queue.enqueue("agent_3", "action_c")

    items = queue.list_pending()
    assert len(items) == 3
    assert items[0]["id"] == id1
    assert items[1]["id"] == id2
    assert items[2]["id"] == id3


    # count returns the number of pending items.
def test_count(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    assert queue.count() == 0

    queue.enqueue("agent_1", "action_a")
    queue.enqueue("agent_2", "action_b")
    assert queue.count() == 2


    # sync deletes all items on success and returns correct counts.
def test_sync_success(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_1", "action_a")
    queue.enqueue("agent_2", "action_b")

    with patch("asqav.client._transport._post", return_value={"signature_id": "sig_123"}):
        result = queue.sync()

    assert result["synced"] == 2
    assert result["failed"] == 0
    assert result["total"] == 2
    assert result["errors"] == []
    assert queue.count() == 0


    # sync keeps failed items in queue and reports errors.
def test_sync_partial_failure(tmp_path: object) -> None:
    call_count = 0

    def mock_post(path: str, data: dict) -> dict:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise Exception("API unreachable")
        return {"signature_id": f"sig_{call_count}"}

    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_1", "action_a")
    queue.enqueue("agent_2", "action_b")

    with patch("asqav.client._transport._post", side_effect=mock_post):
        result = queue.sync()

    assert result["synced"] == 1
    assert result["failed"] == 1
    assert result["total"] == 2
    assert len(result["errors"]) == 1
    assert "API unreachable" in result["errors"][0]["error"]
    # One file should remain
    assert queue.count() == 1


    # sync with empty queue returns zeroes.
def test_sync_empty_queue(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))

    with patch("asqav.client._transport._post") as mock_post:
        result = queue.sync()

    assert result["synced"] == 0
    assert result["failed"] == 0
    assert result["total"] == 0
    mock_post.assert_not_called()


    # clear removes all items and returns count deleted.
def test_clear(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_1", "action_a")
    queue.enqueue("agent_2", "action_b")
    queue.enqueue("agent_3", "action_c")

    deleted = queue.clear()
    assert deleted == 3
    assert queue.count() == 0


    # local_sign creates a file in the specified queue directory.
def test_local_sign_convenience(tmp_path: object) -> None:
    item_id = local_sign("agent_x", "deploy:model", {"version": "2"}, queue_dir=str(tmp_path))

    assert isinstance(item_id, str)
    filepath = tmp_path / f"{item_id}.json"  # type: ignore[operator]
    assert filepath.exists()

    data = json.loads(filepath.read_text())
    assert data["agent_id"] == "agent_x"
    assert data["action_type"] == "deploy:model"


# === CLI tests ===


from typer.testing import CliRunner  # noqa: E402

from asqav.cli import app  # noqa: E402

runner = CliRunner()


    # asqav sync with empty queue prints 'nothing to sync'.
@patch("asqav.init")
def test_cli_sync_empty(mock_init: MagicMock, tmp_path: object) -> None:
    result = runner.invoke(
        app,
        ["sync"],
        env={"ASQAV_API_KEY": "sk_test", "ASQAV_QUEUE_DIR": str(tmp_path)},
    )
    assert result.exit_code == 0
    assert "nothing to sync" in result.output.lower()


    # asqav queue count shows correct count.
def test_cli_queue_count(tmp_path: object) -> None:
    # Pre-populate queue
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_1", "action_a")
    queue.enqueue("agent_2", "action_b")

    result = runner.invoke(
        app,
        ["queue", "count"],
        env={"ASQAV_QUEUE_DIR": str(tmp_path)},
    )
    assert result.exit_code == 0
    assert "2" in result.output


    # asqav queue list shows pending items.
def test_cli_queue_list(tmp_path: object) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_abc", "api:call")

    result = runner.invoke(
        app,
        ["queue", "list"],
        env={"ASQAV_QUEUE_DIR": str(tmp_path)},
    )
    assert result.exit_code == 0
    assert "agent_abc" in result.output
    assert "api:call" in result.output


    # enqueue writes via tmp+rename; no .tmp residue, item parses back cleanly.
def test_enqueue_is_atomic_no_tmp_residue(tmp_path) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    item_id = queue.enqueue("agent_abc", "api:call", {"k": "v"})

    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []
    items = queue.list_pending()
    assert len(items) == 1
    assert items[0]["id"] == item_id
    assert items[0]["context"] == {"k": "v"}


# === path-injection regression (Trustabl #375) ===


    # A traversal queue_dir is rejected before any mkdir/write escapes.
def test_queue_dir_arg_traversal_rejected(tmp_path) -> None:
    target = tmp_path.parent / "escaped_queue"
    with pytest.raises(ValueError, match="path traversal"):
        LocalQueue(queue_dir=str(tmp_path / ".." / "escaped_queue"))
    assert not target.exists()


    # ASQAV_QUEUE_DIR with '..' is rejected, mirroring the credentials fix.
def test_queue_dir_env_traversal_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ASQAV_QUEUE_DIR", str(tmp_path / ".." / "evil_queue"))
    with pytest.raises(ValueError, match="path traversal"):
        LocalQueue()


def test_queue_dir_null_byte_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="null bytes"):
        LocalQueue(queue_dir=str(tmp_path) + "\x00sub")


# === offline Ed25519 self-signed local_sign receipts ===


def test_local_sign_returns_verifiable_ed25519_self_signed_receipt(tmp_path) -> None:
    import asqav

    r = local_sign("agent_local", "tool:call", {"k": "v"}, queue_dir=str(tmp_path))
    assert isinstance(r, str)
    assert r.signed is True
    assert r.self_signed is True
    assert r.receipt is not None
    assert r.jwks is not None
    assert r.receipt["payload"]["self_signed"] is True
    assert r.receipt["payload"]["issuer_id"] == "self-signed:local"
    assert r.receipt["signature"]["alg"] == "Ed25519"

    res = asqav.verify_receipt_offline(r.receipt, r.jwks)
    assert res["verdict"] == "verified", res["axes"]
    assert res["failure_class"] is None
    sig_axis = next(a for a in res["axes"] if a["name"] == "signature")
    assert sig_axis["result"] == "PASS"

    stored = json.loads((tmp_path / f"{r}.json").read_text())
    assert stored["signed"] is True
    assert stored["self_signed"] is True
    assert stored["receipt"] == r.receipt
    assert stored["jwks"] == r.jwks


# NEGCTL: tampered context, tool_name, or alg must fail offline verification.
def test_negctl_local_sign_tampered_receipt_fails_offline_verify(tmp_path) -> None:
    import copy

    import asqav

    r = local_sign("agent_local", "tool:call", {"k": "v"}, queue_dir=str(tmp_path))
    assert r.receipt is not None and r.jwks is not None

    bad_ctx = copy.deepcopy(r.receipt)
    bad_ctx["payload"]["context"]["k"] = "tampered"
    res_ctx = asqav.verify_receipt_offline(bad_ctx, r.jwks)
    assert res_ctx["verdict"] == "unverified"
    assert res_ctx["failure_class"] == "invalid"

    bad_tool = copy.deepcopy(r.receipt)
    bad_tool["payload"]["tool_name"] = "other:tool"
    res_tool = asqav.verify_receipt_offline(bad_tool, r.jwks)
    assert res_tool["verdict"] == "unverified"
    assert res_tool["failure_class"] == "invalid"

    bad_alg = copy.deepcopy(r.receipt)
    bad_alg["signature"]["alg"] = "none"
    res_alg = asqav.verify_receipt_offline(bad_alg, r.jwks)
    assert res_alg["verdict"] == "unverified"


def test_local_sign_chains_consecutive_receipts(tmp_path) -> None:
    import asqav

    r1 = local_sign("agent_chain", "step:1", {"n": 1}, queue_dir=str(tmp_path))
    time.sleep(0.01)
    r2 = local_sign("agent_chain", "step:2", {"n": 2}, queue_dir=str(tmp_path))
    assert r1.receipt is not None and r2.receipt is not None and r2.jwks is not None

    assert r1.receipt["payload"]["previousReceiptHash"] == "0" * 64
    assert r2.receipt["payload"]["previousReceiptHash"] != "0" * 64
    res = asqav.verify_receipt_offline(r2.receipt, r2.jwks, predecessor=r1.receipt)
    assert res["verdict"] == "verified", res["axes"]
    chain_axis = next(a for a in res["axes"] if a["name"] == "chain")
    assert chain_axis["result"] == "PASS"

    other_agent = local_sign("agent_other", "step:1", {"n": 9}, queue_dir=str(tmp_path))
    assert other_agent.receipt is not None
    assert other_agent.receipt["payload"]["previousReceiptHash"] == "0" * 64
    bad = asqav.verify_receipt_offline(r2.receipt, r2.jwks, predecessor=other_agent.receipt)
    assert bad["verdict"] == "unverified"
    assert bad["failure_class"] == "invalid"


def test_local_sign_marks_unsigned_when_cryptography_missing(tmp_path) -> None:
    with patch("asqav.local._load_or_create_local_ed25519", return_value=None):
        r = local_sign("agent_u", "tool:u", {"k": 1}, queue_dir=str(tmp_path))
    assert isinstance(r, str)
    assert r.signed is False
    assert r.self_signed is False
    assert r.receipt is None
    assert r.jwks is None
    stored = json.loads((tmp_path / f"{r}.json").read_text())
    assert stored["signed"] is False
    assert stored["self_signed"] is False
    assert "not signed yet" in stored["note"]


def test_local_sign_persists_key_with_env_path_and_rejects_traversal(
    tmp_path, monkeypatch
) -> None:
    key_file = tmp_path / "keys" / "local-ed25519.pem"
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(key_file))
    q1 = tmp_path / "q1"
    q2 = tmp_path / "q2"
    r1 = local_sign("a1", "act:1", queue_dir=str(q1))
    r2 = local_sign("a2", "act:2", queue_dir=str(q2))
    assert r1.receipt is not None and r2.receipt is not None
    assert r1.receipt["signature"]["kid"] == r2.receipt["signature"]["kid"]
    assert key_file.exists()
    assert (key_file.stat().st_mode & 0o777) == 0o600

    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(tmp_path / ".." / "evil.pem"))
    with pytest.raises(ValueError, match="path traversal"):
        local_sign("a3", "act:3", queue_dir=str(q1))


def test_local_sign_refuses_symlink_key_path(tmp_path, monkeypatch) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    pem = Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    target = tmp_path / "real.pem"
    target.write_bytes(pem)
    link = tmp_path / "link.pem"
    link.symlink_to(target)
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(link))
    with pytest.raises(ValueError, match="symlink"):
        local_sign("a_sym", "act:sym", queue_dir=str(tmp_path / "q"))
    assert target.read_bytes() == pem

    dangling = tmp_path / "dangling.pem"
    dangling.symlink_to(tmp_path / "missing.pem")
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(dangling))
    with pytest.raises(ValueError, match="symlink"):
        local_sign("a_sym2", "act:sym2", queue_dir=str(tmp_path / "q"))
    assert not (tmp_path / "missing.pem").exists()


def test_local_sign_exclusive_key_create_does_not_clobber_winner(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    import asqav

    key_file = tmp_path / "keys" / "local-ed25519.pem"
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(key_file))
    winner = Ed25519PrivateKey.generate()
    winner_pem = winner.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    real_link = os.link

    def raced_link(src, dst):
        if Path(dst) == key_file and not key_file.exists():
            key_file.write_bytes(winner_pem)
            raise FileExistsError(dst)
        return real_link(src, dst)

    monkeypatch.setattr(os, "link", raced_link)
    r = local_sign("a_race", "act:race", {"step": 1}, queue_dir=str(tmp_path / "q"))
    assert key_file.read_bytes() == winner_pem
    assert r.receipt is not None and r.jwks is not None
    assert asqav.verify_receipt_offline(r.receipt, r.jwks)["verdict"] == "verified"
    assert not list(key_file.parent.glob("*.tmp"))


def test_local_sign_importerror_and_non_ed25519_and_skip_unsigned_chain(
    tmp_path, monkeypatch
) -> None:
    import builtins

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    import asqav

    real_import = builtins.__import__

    def block_crypto(name, *args, **kwargs):
        if name == "cryptography" or name.startswith("cryptography."):
            raise ImportError("simulated missing cryptography")
        return real_import(name, *args, **kwargs)

    # Signed A, real ImportError unsigned B, then signed C chains to A.
    r1 = local_sign("a_mix", "step:1", {"n": 1}, queue_dir=str(tmp_path / "q"))
    monkeypatch.setattr(builtins, "__import__", block_crypto)
    r_unsigned = local_sign("a_mix", "step:u", {"n": 2}, queue_dir=str(tmp_path / "q"))
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert r_unsigned.signed is False and r_unsigned.receipt is None

    r3 = local_sign("a_mix", "step:3", {"n": 3}, queue_dir=str(tmp_path / "q"))
    assert r1.receipt is not None and r3.receipt is not None and r3.jwks is not None
    res = asqav.verify_receipt_offline(r3.receipt, r3.jwks, predecessor=r1.receipt)
    assert res["verdict"] == "verified", res["axes"]

    # 2. Non-Ed25519 PEM raises ValueError.
    ec_key = ec.generate_private_key(ec.SECP256R1())
    ec_pem = ec_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    bad_key = tmp_path / "ec.pem"
    bad_key.write_bytes(ec_pem)
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(bad_key))
    with pytest.raises(ValueError, match="not Ed25519"):
        local_sign("a_bad", "step:bad", queue_dir=str(tmp_path / "q"))


def test_local_sign_burst_chain_sync_and_ephemeral_key_cap(tmp_path) -> None:
    import asqav
    from asqav import local as local_mod

    q_dir = tmp_path / "burst"
    r1 = local_sign("a_burst", "step:1", {"n": 1}, queue_dir=str(q_dir))
    r2 = local_sign("a_burst", "step:2", {"n": 2}, queue_dir=str(q_dir))
    r3 = local_sign("a_burst", "step:3", {"n": 3}, queue_dir=str(q_dir))
    assert r1.receipt and r2.receipt and r3.receipt and r3.jwks
    v2 = asqav.verify_receipt_offline(r2.receipt, r2.jwks, predecessor=r1.receipt)
    v3 = asqav.verify_receipt_offline(r3.receipt, r3.jwks, predecessor=r2.receipt)
    assert v2["verdict"] == "verified"
    assert v3["verdict"] == "verified"

    posted: list[tuple[str, dict]] = []

    def fake_post(path, body):
        posted.append((path, body))
        return {"ok": True}

    q = LocalQueue(queue_dir=str(q_dir))
    with patch("asqav.client._transport._post", side_effect=fake_post):
        summary = q.sync()
    assert summary == {"synced": 3, "failed": 0, "total": 3, "errors": []}
    assert q.count() == 0
    assert len(posted) == 3
    for _path, body in posted:
        assert "receipt" not in body and "jwks" not in body

    for i in range(local_mod._EPHEMERAL_KEYS_MAX + 5):
        local_mod._load_or_create_local_ed25519(tmp_path / f"ephem_{i}", use_default_key=False)
    assert len(local_mod._EPHEMERAL_KEYS) <= local_mod._EPHEMERAL_KEYS_MAX
