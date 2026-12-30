# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Seeded fuzz targets; by hand with --seconds, --seed and --out."""

from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import io
import json
import random
import re
import socket
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx

import asqav
from asqav import strict_json
from asqav.client import _transport
from asqav.verifier import pack_verify, vc_export, verify_receipt
from asqav.verifier.oracle import runner
from asqav.verifier.oracle.adapters import aerf, asqav_native, w3c_vc

ROOT = Path(__file__).resolve().parents[2]
VECTORS = ROOT / "verifier" / "conformance-vectors"
FIXTURES = ROOT / "python" / "tests" / "fixtures"
SLOW_SECONDS = 10.0
REFUSALS = (
    asqav.AsqavError,
    strict_json.DuplicateMemberError,
    strict_json.UnsafeIntegerError,
    strict_json.ProfileIntegerError,
    ConnectionError,
    TimeoutError,
)


def _deep(depth: int, leaf: Any = 0) -> Any:
    for _ in range(depth):
        leaf = [leaf]
    return leaf


ODD_VALUES: list[Any] = [
    None,
    True,
    False,
    0,
    -1,
    1.5,
    1e308,
    2**53,
    float("nan"),
    float("inf"),
    "",
    "x",
    " ",
    "0",
    "\x00",
    "\ud800",
    "\U0001f600",
    "a" * 5000,
    "2026-02-30T00:00:00Z",
    "0001-01-01T00:00:00+14:00",
    "9999-12-31T23:59:59-14:00",
    "2026-12-24T00:00:60Z",
    "2026-12-24",
    "sha256:",
    "====",
    "-1",
    [],
    {},
    [None],
    [[]],
    [{}],
    {"": None},
    {"x": {}},
    [1, "x", None],
    _deep(300),
]
STATUSES = [200] * 12 + [201, 202, 204, 206, 302, 400, 401, 403, 404, 409, 422, 429, 500, 502, 503]
RAW_BODIES = [
    b"",
    b" ",
    b"null",
    b"[]",
    b"{}",
    b'"x"',
    b"0",
    b"true",
    b"NaN",
    b"-Infinity",
    b"1e999",
    b"9" * 5000,
    b"-" * 10,
    b"<html><body>502 Bad Gateway</body></html>",
    b'{"a":1,"a":2}',
    b'{"id":',
    b"\xff\xfe\x00",
    b"\xef\xbb\xbf{}",
    b"{}\r\n{}",
    b"\x00",
    b'{"a":"\\ud800"}',
    b"[" * 100_000,
    b'{"a":' * 100_000,
    b"{" + b" " * 1_000_000 + b"}",
    '{"a":1}'.encode("utf-16"),
    b'{"detail":[{"loc":[]}]}',
    b'{"detail":[{"loc":null,"msg":1}]}',
    b'{"detail":[1]}',
    b'{"detail":{"message":{}}}',
    b'{"error":[[]],"code":{}}',
    b'{"detail":[{"loc":5}]}',
]


def _paths(node: Any, prefix: tuple = ()) -> list[tuple]:
    out, stack = [], [(node, prefix)]
    while stack:
        cur, path = stack.pop()
        if path:
            out.append(path)
        if isinstance(cur, dict):
            stack.extend((v, (*path, k)) for k, v in cur.items())
        elif isinstance(cur, list):
            stack.extend((v, (*path, i)) for i, v in enumerate(cur))
    return out


def _mutate_text(rng: random.Random, text: str) -> str:
    at = rng.randrange(len(text) + 1)
    kind = rng.randrange(7)
    if kind == 0:
        return text[:at]
    if kind == 1:
        return text[:at] + rng.choice(["\x00", " ", "\ud800", "=", "A", "\u0130", "\n"]) + text[at:]
    if kind == 2 and text:
        at %= len(text)
        return text[:at] + chr((ord(text[at]) ^ 1) or 1) + text[at + 1 :]
    if kind == 3:
        return text.swapcase()
    if kind == 4:
        return text + "="
    if kind == 5:
        return text.replace("+", "-").replace("/", "_")
    return text[::-1]


def mutate(rng: random.Random, doc: Any) -> Any:
    """One to three structural edits on a copy of a JSON document."""
    doc = copy.deepcopy(doc)
    for _ in range(rng.choice([1, 1, 1, 2, 3])):
        paths = _paths(doc)
        if not paths:
            return copy.deepcopy(rng.choice(ODD_VALUES))
        path = rng.choice(paths)
        parent = doc
        for step in path[:-1]:
            parent = parent[step]
        key, kind = path[-1], rng.randrange(6)
        if kind == 0:
            del parent[key]
        elif kind == 1 and isinstance(parent, list):
            rng.shuffle(parent)
        elif kind == 2 and isinstance(parent, list):
            parent.append(copy.deepcopy(parent[key]))
        elif kind == 2:
            parent[rng.choice(["", "x", "payload", "signature", key.upper()])] = parent[key]
        elif kind in (3, 4) and isinstance(parent[key], str):
            parent[key] = _mutate_text(rng, parent[key])
        else:
            parent[key] = copy.deepcopy(rng.choice(ODD_VALUES))
    return doc


def mutate_bytes(rng: random.Random, raw: bytes) -> bytes:
    at = rng.randrange(len(raw) + 1)
    kind = rng.randrange(9)
    if kind == 0:
        return raw[:at]
    if kind == 1:
        return b"\xef\xbb\xbf" + raw
    if kind == 2:
        return raw.replace(b"\n", b"\r\n")
    if kind == 3:
        return (
            raw[:at]
            + rng.choice([b"\x00", b"\xff", b"\xed\xa0\x80", b"NaN", b"1e999", b","])
            + raw[at:]
        )
    if kind == 4 and raw:
        at %= len(raw)
        return raw[:at] + bytes([raw[at] ^ (1 << rng.randrange(8))]) + raw[at + 1 :]
    if kind == 5:
        return raw.decode("utf-8", "replace").encode(rng.choice(["utf-16", "utf-32", "utf-8-sig"]))
    if kind == 6:
        return raw + raw
    if kind == 7:
        return b"[" * rng.choice([100, 5000, 100_000]) + raw
    return rng.choice(RAW_BODIES)


class Finding(Exception):
    """An answer that is wrong although nothing was raised."""


class Target:
    """make(rng) builds an input, run(input) must refuse or answer."""

    refusals: tuple = ()

    def make(self, rng: random.Random) -> Any:
        raise NotImplementedError

    def run(self, case: Any) -> str:
        raise NotImplementedError

    def learn(self, case: Any, outcome: str) -> None:
        return None


def _vocabulary() -> list[str]:
    names: set[str] = set()
    for path in (ROOT / "python" / "src" / "asqav" / "client").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        names.update(re.findall(r'(?:\.get\(|\[|require_field\(\w+, )"(\w+)"', text))
    return sorted(names)


def _argument(param: inspect.Parameter) -> Any:
    kind = str(param.annotation)
    if param.name == "peer_receipt":
        folder = VECTORS / "asqav-31-counterparty-scope-match"
        ack, _, origin, _ = runner.load_inputs(folder, "asqav-native")
        return {**origin, "signature_id": ack["payload"]["counterparty_binding"]["receipt_ref"]}
    if kind == "Span":
        return asqav.client.Span(span_id="abc123", name="read", start_time=1.0)
    for word, value in (
        ("list[dict", [{"action_type": "tool:read"}]),
        ("dict", {"a": 1}),
        ("list", ["x"]),
        ("bool", True),
        ("int", 1),
        ("float", 1.0),
        ("bytes", b"x" * 32),
    ):
        if kind.startswith(word):
            return value
    return "x"


def _agent() -> Any:
    fields = inspect.signature(asqav.Agent).parameters.values()
    values = {p.name: _argument(p) for p in fields if p.default is inspect.Parameter.empty}
    return asqav.Agent(**values)


class ServerAnswers(Target):
    """Every public client call against every shape of server answer."""

    refusals = REFUSALS

    def __init__(self) -> None:
        self.names = _vocabulary()
        self.calls = self._calls()
        self.corpus: dict[str, list[Any]] = {}
        self.seen: set[tuple[str, str]] = set()

    def _calls(self) -> dict[str, Callable]:
        calls = {}
        for name in sorted(set(asqav.__all__) | set(dir(asqav.client))):
            func = getattr(asqav, name, None) or getattr(asqav.client, name, None)
            if (
                inspect.isfunction(func)
                and func.__module__.startswith("asqav.client")
                and not name.startswith("_")
                and name != "init"
            ):
                calls[name] = func
        for name, func in inspect.getmembers(asqav.Agent):
            if not name.startswith("_") and callable(func):
                calls[f"Agent.{name}"] = func
        return calls

    def make(self, rng: random.Random) -> Any:
        name = rng.choice(sorted(self.calls))
        if rng.random() < 0.15:
            body = rng.choice(RAW_BODIES)
        else:
            pool = self.corpus.get(name)
            if pool and rng.random() < 0.8:
                doc = mutate(rng, rng.choice(pool))
            else:
                doc = {
                    key: rng.choice(["x", "x", 1, "2026-12-24T00:00:00Z", [], {}, {"x": 1}])
                    for key in self.names
                    if rng.random() < 0.95
                }
            body = json.dumps(doc).encode()
        return {"call": name, "status": rng.choice(STATUSES), "body": body}

    def learn(self, case: Any, outcome: str) -> None:
        if (case["call"], outcome) not in self.seen and case["status"] < 300:
            self.seen.add((case["call"], outcome))
            with contextlib.suppress(ValueError, RecursionError):
                doc = json.loads(case["body"])
                if isinstance(doc, dict):
                    self.corpus.setdefault(case["call"], []).append(doc)

    def run(self, case: Any) -> str:
        served = []

        def answer(request: httpx.Request) -> httpx.Response:
            served.append(request.url.path)
            if len(served) > 50:
                raise Finding("more than 50 requests for one call")
            return httpx.Response(case["status"], content=case["body"])

        client = httpx.Client(
            transport=httpx.MockTransport(answer), base_url="http://stub.invalid"
        )
        func = self.calls[case["call"]]
        args = [
            p
            for p in inspect.signature(func).parameters.values()
            if p.default is p.empty
            and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ]
        first = [_agent()] if args and args[0].name in ("self", "agent") else []
        kwargs = {p.name: _argument(p) for p in args[len(first) :]}
        with (
            mock.patch.object(_transport, "_client", client),
            mock.patch.object(_transport, "_api_key", "sk_test_stub"),
            mock.patch.object(_transport, "_api_base", "http://stub.invalid"),
            mock.patch.object(httpx, "get", lambda url, **kw: client.get(url)),
            mock.patch("time.sleep", lambda _s: None),
        ):
            func(*first, **kwargs)
        return "answered"


def _vector_inputs() -> list[tuple[str, str, tuple]]:
    manifest = json.loads((VECTORS / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for row in manifest:
        folder, fmt = VECTORS / row["dir"], row["format"]
        with contextlib.suppress(ValueError):
            out.append((folder.name, fmt, runner.load_inputs(folder, fmt)))
    return out


#: Outer members that no signature of the format covers
UNSIGNED = {
    "aerf": aerf._STRIP,
    "agentreceipts": {"proof"},
    "authproof": {"signature"},
    "pipelock-evidence-v2": {"signature"},
    "w3c-vc": {"proof"},
}


def _signed_part(fmt: str, doc: Any) -> Any:
    """What the signature covers: a change to anything else may still verify."""
    if not isinstance(doc, dict):
        return doc
    if fmt in UNSIGNED:
        signed = {k: v for k, v in doc.items() if k not in UNSIGNED[fmt]}
        if fmt == "w3c-vc":
            # The proof members beside proofValue are signed too
            signed["proof"] = w3c_vc._proof_options(doc)
        return signed
    if isinstance(doc.get("payload"), dict):
        return doc["payload"]
    return asqav_native._flat_signed_fields(doc)


def _signed_bytes(fmt: str, doc: Any) -> bytes | None:
    """Canonical signing bytes from the format's own adapter."""
    adapter = next((a for a in runner.ADAPTERS if a.name == fmt), None)
    if adapter is None or not isinstance(doc, dict):
        return json.dumps(_signed_part(fmt, doc), sort_keys=True).encode("utf-8")
    try:
        return adapter.signing_input(doc)
    except Exception:
        return None


def _signed_changed(fmt: str, source: Any, receipt: Any) -> bool:
    before = _signed_bytes(fmt, source)
    after = _signed_bytes(fmt, receipt)
    return before is None or after is None or before != after


class Receipts(Target):
    """Broken receipts, keys and predecessors through both verifiers."""

    def __init__(self) -> None:
        self.rows = _vector_inputs()

    def make(self, rng: random.Random) -> Any:
        name, fmt, inputs = rng.choice(self.rows)
        inputs = list(inputs)
        slot = rng.choice([0, 0, 0, 0, 1, 2, 3])
        if inputs[slot] is not None:
            inputs[slot] = mutate(rng, inputs[slot])
        return {
            "vector": name,
            "slot": slot,
            "inputs": inputs,
            "engine": rng.choice(["oracle", "standalone"] if fmt == "asqav-native" else ["oracle"]),
        }

    def run(self, case: Any) -> str:
        receipt, predecessor, originating, keys = case["inputs"]
        if case["engine"] == "oracle":
            verdict = runner.verify_inputs(receipt, predecessor, originating, keys).verdict
        else:
            verdict = verify_receipt.run_structured(
                receipt, keys, predecessor, counterparty=originating
            )["verdict"]
        if case["slot"] == 0 and str(verdict).startswith("verified"):
            fmt, source = next((f, i[0]) for n, f, i in self.rows if n == case["vector"])
            if _signed_changed(fmt, source, receipt):
                raise Finding(f"changed receipt answered {verdict}: {case['vector']}")
        return f"{case['engine']} {verdict}"


class ReceiptFiles(Target):
    """The standalone verifier program on broken receipt and key files."""

    def __init__(self) -> None:
        self.rows = [
            (n, i) for n, f, i in _vector_inputs() if f == "asqav-native" and isinstance(i[3], dict)
        ]

    def make(self, rng: random.Random) -> Any:
        name, inputs = rng.choice(self.rows)
        files = [json.dumps(inputs[0], indent=1).encode(), json.dumps(inputs[3]).encode()]
        slot = rng.choice([0, 0, 1])
        files[slot] = mutate_bytes(rng, files[slot])
        return {"vector": name, "slot": slot, "files": files}

    def run(self, case: Any) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "receipt.json", Path(tmp) / "jwks.json"]
            for path, raw in zip(paths, case["files"], strict=True):
                path.write_bytes(raw)
            argv = ["verify", "--offline", "--receipt", str(paths[0]), "--jwks", str(paths[1])]
            out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = verify_receipt.main()
        if code == 0:
            try:
                receipt, _jwks = [json.loads(raw) for raw in case["files"]]
            except ValueError as exc:
                raise Finding("exit code 0 for a file that is not JSON") from exc
            source = next(i for n, i in self.rows if n == case["vector"])[0]
            fmt = "asqav-native"
            if _signed_changed(fmt, source, receipt):
                raise Finding(f"exit code 0 for a changed receipt: {case['vector']}")
        return f"exit {code}"


class Packs(Target):
    """Audit packs, VC export and attestation receipts from broken documents."""

    refusals = (ValueError,)

    def __init__(self) -> None:
        pack = json.loads(
            (FIXTURES / "audit_pack_offline_2026_10_11.json").read_text(encoding="utf-8")
        )
        self.pack = pack.get("pack", pack)
        self.jwks = pack.get("jwks")
        self.rows = _vector_inputs()

    def make(self, rng: random.Random) -> Any:
        if rng.random() < 0.5:
            return {"kind": "pack", "doc": mutate(rng, self.pack), "jwks": self.jwks}
        return {"kind": "vc", "doc": mutate(rng, rng.choice(self.rows)[2][0])}

    def run(self, case: Any) -> str:
        if case["kind"] == "vc":
            vc_export.to_vc_envelope(case["doc"])
            return "exported"
        return str(pack_verify.verify_pack(case["doc"], jwks=case["jwks"])["status"])


TARGETS: dict[str, Callable[[], Target]] = {
    "server-answers": ServerAnswers,
    "receipts": Receipts,
    "receipt-files": ReceiptFiles,
    "packs": Packs,
}


def _where(exc: BaseException) -> str:
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if "/src/asqav/" in f.filename]
    if not frames:
        return "outside"
    return f"{frames[-1].filename.split('/src/asqav/')[-1]}:{frames[-1].lineno}"


def _refuse_network(*args: Any, **_: Any) -> Any:
    raise AssertionError(f"the test reached for the network: {args[-1]!r}")


@contextlib.contextmanager
def no_network() -> Any:
    """Refuse every socket connect and every name lookup."""
    with (
        mock.patch.object(socket.socket, "connect", _refuse_network),
        mock.patch.object(socket.socket, "connect_ex", _refuse_network),
        mock.patch.object(socket, "getaddrinfo", _refuse_network),
    ):
        yield


def _keep_smallest(kept: dict, key: str, case: Any) -> None:
    size = len(repr(case))
    if key not in kept or size < kept[key][0]:
        kept[key] = (size, key, case)


@no_network()
def fuzz(name: str, seed: int, *, runs: int | None = None, seconds: float | None = None) -> dict:
    """Run one target; keep the smallest input per exception and place."""
    # Slow inputs are telemetry, since runner load alone can cause them
    target, rng = TARGETS[name](), random.Random(f"{name}-{seed}")
    findings: dict[str, tuple[int, str, Any]] = {}
    slow: dict[str, tuple[int, str, Any]] = {}
    outcomes: dict[str, int] = {}
    began, count = time.monotonic(), 0
    while (runs is None or count < runs) and (
        seconds is None or time.monotonic() - began < seconds
    ):
        count += 1
        case = target.make(rng)
        start, key = time.monotonic(), None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                outcome = target.run(case)
        except target.refusals as exc:
            outcome = f"refused {type(exc).__name__}"
        except (Exception, SystemExit) as exc:
            detail = str(exc) if isinstance(exc, Finding) else _where(exc)
            outcome = key = f"{type(exc).__name__} {detail}"
        late = time.monotonic() - start > SLOW_SECONDS
        target.learn(case, outcome)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if key:
            _keep_smallest(findings, key, case)
        if late:
            _keep_smallest(slow, f"slow {outcome}", case)
    return {
        "target": name,
        "seed": seed,
        "runs": count,
        "seconds": round(time.monotonic() - began, 1),
        "outcomes": outcomes,
        "findings": findings,
        "slow": slow,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=[*TARGETS, "all"], default="all")
    parser.add_argument("--seed", type=int, default=1224)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--out", type=Path, help="folder for the input of every finding")
    args = parser.parse_args()
    bad = 0
    for name in TARGETS if args.target == "all" else [args.target]:
        result = fuzz(name, args.seed, seconds=args.seconds)
        summary = (
            f"{name}: seed {args.seed}, {result['runs']} runs, {result['seconds']} s, "
            f"{len(result['findings'])} findings, {len(result['slow'])} slow"
        )
        print(summary, flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}-{args.seed}-summary.json").write_text(
                json.dumps(
                    [summary, result["outcomes"], [k for _s, k, _c in result["findings"].values()]],
                    indent=1,
                ),
                encoding="utf-8",
            )
        kept = [*result["findings"].values(), *result["slow"].values()]
        for index, (size, key, case) in enumerate(kept):
            print(f"  {size:>8} {key}")
            if args.out:
                (args.out / f"{name}-{args.seed}-{index}.txt").write_text(
                    f"{key}\n{case!r}\n", encoding="utf-8", errors="backslashreplace"
                )
        bad += len(kept)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
