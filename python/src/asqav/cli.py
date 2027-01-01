"""asqav CLI - AI agent governance from the terminal (pip install asqav[cli]).
Every command wraps a public Python API; run ``asqav --help`` for the list."""

from __future__ import annotations

import sys
from typing import Any

try:
    import typer
except ImportError:
    print('CLI requires typer. Install with: pip install "asqav[cli]"', file=sys.stderr)
    # Exit 1 does not block the harness, so the PreToolUse gate must exit 2.
    sys.exit(2 if sys.argv[1:3] == ["hook", "pretool"] else 1)

from asqav import __version__
from asqav._sdk_constants import POLICY_ACTIONS
from asqav._useragent import USER_AGENT

# Harness hooks (Claude Code PostToolUse/PreToolUse); not asqav/hooks.py,
# which is in-process sign callbacks the agent opts into.
from asqav.cli_hook import hook_app
from asqav.client._errors import AsqavResponseError, require_list
from asqav.credentials import resolve_api_base, resolve_api_key

app = typer.Typer(
    name="asqav",
    help="AI agent governance - audit trails, policy enforcement, compliance.",
    no_args_is_help=True,
    add_completion=False,
)

agents_app = typer.Typer(
    name="agents",
    help="Manage agents.",
    no_args_is_help=True,
)
app.add_typer(agents_app, name="agents")

queue_app = typer.Typer(
    name="queue",
    help="Manage local offline queue.",
    no_args_is_help=True,
)
app.add_typer(queue_app, name="queue")

budget_app = typer.Typer(
    name="budget",
    help="Check or record agent spend (wraps asqav.BudgetTracker).",
    no_args_is_help=True,
)
app.add_typer(budget_app, name="budget")

compliance_app = typer.Typer(
    name="compliance",
    help="Compliance bundle export (wraps asqav.compliance.export_bundle).",
    no_args_is_help=True,
)
app.add_typer(compliance_app, name="compliance")
app.add_typer(hook_app, name="hook")


def _seg(value: object) -> str:
    from asqav.client._transport import _segment

    try:
        return _segment(value)
    except ValueError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc


def _local_queue() -> Any:
    from asqav.local import LocalQueue

    try:
        return LocalQueue()
    except PermissionError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc


def _require_secure(url: str) -> None:
    from asqav._http import require_secure_url

    try:
        require_secure_url(url)
    except ValueError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc


def _version_callback(value: bool) -> None:
    if value:
        print(f"asqav {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    # AI agent governance - audit trails, policy enforcement, compliance.
    pass


_ANCHOR_TEXT = {
    "confirmed": "confirmed (external timestamp verified)",
    "pending": "pending (normal for a fresh receipt; run verify again later)",
    "unknown": "not reported",
}

_ALGORITHM_HINTS = {
    "ml-dsa-65": "post-quantum signature",
    "ml-dsa-87": "post-quantum signature",
    "ed25519": "elliptic-curve signature",
}


_VERIFY_LIMITS = (
    "Chain file: --strict also refuses an unknown key, unread lines, a run without an end "
    "receipt and a file without tool calls. No check finds a chain that was deleted, cut back "
    "to an earlier end receipt, or rewritten by whoever holds the key. Times are the signer's "
    "own clock."
)
_WRAP_LIMITS = (
    "Limits: newline-delimited stdio only, not HTTP servers or an agent's built-in tools. "
    "A line that cannot be read safely is passed on, signed as unread, and makes "
    "verify --strict fail; a server that prints logs with a brace to stdout causes that too. "
    "A receipt holds the tool name and request id in clear and a SHA-256 of the line, not the "
    "arguments. Its decision 'allow' means no policy was checked. It proves that the call was "
    "seen and signed, not that it ran. If signing fails partway through a batch, "
    "the whole batch is refused. Receipts for calls signed before the failure remain. "
    "Give each server its own file: a file in use is refused, and an existing file keeps its "
    "mode. The server runs as the same user and can read the key."
)


@app.command(epilog=_VERIFY_LIMITS)
def verify(
    signature_id: str = typer.Argument(help="Signature ID or chain file (.json) to verify."),
    output: str = typer.Option(
        "text", "--output", "-o", help="Output format: text or json."
    ),
    strict: bool = typer.Option(
        False, "--strict", help="Chain file only: also refuse what is listed below."
    ),
    public_key: str | None = typer.Option(
        None, "--public-key", help="Chain file only: the base64 Ed25519 key to trust."
    ),
) -> None:
    """Verify a signature by ID (public, no auth needed), or offline a .json
    chain file written by `asqav wrap`; a rejected receipt exits 1."""
    if signature_id.endswith(".json"):
        _verify_chain_file(signature_id, output, strict, public_key)
        return
    if strict or public_key:
        print("Error: --strict and --public-key need a .json chain file", file=sys.stderr)
        raise typer.Exit(code=2)

    import json as json_mod
    import urllib.error

    import httpx

    from asqav import APIError, AsqavError, verify_signature
    from asqav.client._verify import _signature_valid

    try:
        result = verify_signature(signature_id)
    except APIError as exc:
        if exc.status_code == 404:
            print(f"Signature not found: {signature_id}")
            raise typer.Exit(code=1) from exc
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    except AsqavError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    except (httpx.RequestError, urllib.error.URLError) as exc:
        # Connection refused / DNS / timeout: one readable line, no traceback.
        print(f"Error: could not reach the Asqav API ({exc})")
        raise typer.Exit(code=1) from exc

    if output == "json":
        print(json_mod.dumps(_verify_json(result), indent=2, default=str))
    else:
        _print_verify_text(result)
    # A server rejection exits non-zero; a pending anchor alone does not.
    if not _signature_valid(result):
        raise typer.Exit(code=1)


def _verify_chain_file(path: str, output: str, strict: bool, public_key: str | None) -> None:
    import json as json_mod

    from asqav.wrap import ChainError, verify_file

    try:
        report = verify_file(path, strict=strict, public_key=public_key)
    except ChainError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise typer.Exit(code=1) from exc
    if output == "json":
        print(json_mod.dumps(report, indent=2))
    else:
        trust = "trusted" if report["key_trusted"] else "NOT trusted, taken from the file"
        status = report["status"] + ("" if report["key_trusted"] else ", KEY NOT TRUSTED")
        print(f"{status}: {report['tool_calls']} tool calls, {report['receipts']} receipts")
        print(f"Key: {report['public_key']} ({trust})")
        print("Time: the signer's own clock, no external timestamp")
        for problem in report["problems"]:
            print(f"Problem: {problem}")
    if report["problems"]:
        raise typer.Exit(code=1)


@app.command("wrap", epilog=_WRAP_LIMITS)
def wrap_cmd(
    command: list[str] = typer.Argument(help="The MCP server command, after --."),
    out: str = typer.Option(..., "--out", help="Chain file to write or continue."),
    local: bool = typer.Option(
        False, "--local", help="Sign with this machine's key, no account. Required for now."
    ),
    agent: str | None = typer.Option(None, "--agent", help="Agent name in the receipts."),
) -> None:
    """Sign the MCP tool calls of one stdio server before they are passed on.
    Put it before the server command in the MCP client's configuration."""
    from asqav.wrap import ChainError, run_wrap

    if not local:
        print("Error: only --local signing is available", file=sys.stderr)
        raise typer.Exit(code=2)
    try:
        code = run_wrap(command, out, agent)
    except (ChainError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=code)


NOT_PROVEN = (
    "Completeness of the record set: a verifier sees only the receipts presented to it.",
    "Honesty of the operator's inputs: a valid signature proves the record was signed, "
    "not that its contents are true.",
)


def _yes_no_axis(value: bool, yes: str, no: str) -> str:
    return yes if value else no


def _tsa_party(independence: str | None) -> str:
    if independence == "valid":
        return "independent TSA"
    if independence == "invalid":
        return "TSA, independence failed"
    return "TSA, independence pending"


def _verify_json(result: Any) -> dict[str, Any]:
    # JSON form of a verification, with the signature and anchor axes on top.
    from asqav.client._verify import _anchor_state, _signature_valid

    detail = result.verification_detail
    return {
        "signature_id": result.signature_id,
        "signature_valid": _signature_valid(result),
        "anchor": _anchor_state(detail),
        "agent_id": result.agent_id,
        "agent_name": result.agent_name,
        "action_id": result.action_id,
        "action_type": result.action_type,
        "algorithm": result.algorithm,
        "signed_at": result.signed_at,
        "verified": result.verified,
        "verification_url": result.verification_url,
        "not_proven": list(NOT_PROVEN),
        "verification_detail": (
            {
                "signer_key_match": detail.signer_key_match,
                "signature_valid": detail.signature_valid,
                "algorithm_match": detail.algorithm_match,
                "agent_active": detail.agent_active,
                "validation_label": detail.validation_label,
                "signed_at_skew_seconds": detail.signed_at_skew_seconds,
                "chain_valid": detail.chain_valid,
                "anchor_status_ots": detail.anchor_status_ots,
                "anchor_status_rfc3161": detail.anchor_status_rfc3161,
                "anchor_independent_rfc3161": detail.anchor_independent_rfc3161,
                "missing_fields": detail.missing_fields,
            }
            if detail
            else None
        ),
    }


def _verify_status(result: Any) -> str:
    # Headline: valid only when the server accepts it or just the anchor waits.
    from asqav.client import VerificationDetail
    from asqav.client._verify import _signature_valid

    if _signature_valid(result):
        return "valid"
    detail = result.verification_detail
    label = detail.validation_label if isinstance(detail, VerificationDetail) else ""
    return f"invalid ({label})" if label else "invalid"


def _algorithm_display(algorithm: Any) -> str:
    name = str(algorithm or "")
    hint = _ALGORITHM_HINTS.get(name.lower())
    return f"{name} ({hint})" if hint else name


def _verify_verdict_line(sig_valid: bool, anchor: str) -> str:
    if not sig_valid:
        return "REJECTED - verification failed; do not trust this receipt."
    if anchor == "confirmed":
        return "VERIFIED - signature and external timestamp match this record."
    if anchor == "pending":
        return (
            "VERIFIED (timestamp pending) - signature matches this record; "
            "external timestamp is still confirming."
        )
    return "VERIFIED - signature matches this record."


def _anchor_display(sig_valid: bool, anchor: str) -> str:
    if not sig_valid and anchor != "invalid":
        return "skipped (signature is invalid)"
    return _ANCHOR_TEXT.get(anchor, anchor)


def _print_verify_detail(detail: Any, sig_valid: bool) -> None:
    print(f"Validation: {detail.validation_label}")
    print(f"Key binding: {_yes_no_axis(detail.signer_key_match, 'matches', 'changed')}")
    print(f"Algorithm: {_yes_no_axis(detail.algorithm_match, 'matches', 'mismatch')}")
    if detail.chain_valid is not None:
        print(f"Chain valid: {detail.chain_valid}")
        print(f"Chain link: {'valid' if detail.chain_valid else 'invalid'}")
    if detail.anchor_status_ots is not None and (
        sig_valid or detail.anchor_status_ots != "pending"
    ):
        print(f"OpenTimestamps (Bitcoin): {detail.anchor_status_ots}")
    if detail.anchor_status_rfc3161 is not None and (
        sig_valid or detail.anchor_status_rfc3161 != "pending"
    ):
        print(
            f"RFC 3161 timestamp ({_tsa_party(detail.anchor_independent_rfc3161)}): "
            f"{detail.anchor_status_rfc3161}"
        )
    if detail.signed_at_skew_seconds is not None:
        print(f"Clock difference / signed_at skew: {detail.signed_at_skew_seconds}s")
    if detail.missing_fields:
        print(f"Missing fields: {', '.join(detail.missing_fields)}")


def _print_verify_text(result: Any) -> None:
    from asqav.client._verify import _anchor_state, _signature_valid

    sig_valid = _signature_valid(result)
    anchor = _anchor_state(result.verification_detail)
    print(f"Verdict: {_verify_verdict_line(sig_valid, anchor)}")
    print(f"Signature: {_verify_status(result)}")
    print(f"Anchor: {_anchor_display(sig_valid, anchor)}")
    print(f"Agent: {result.agent_name} ({result.agent_id})")
    print(f"Action: {result.action_type}")
    print(f"Signing algorithm: {_algorithm_display(result.algorithm)}")
    if result.verification_detail is not None:
        _print_verify_detail(result.verification_detail, sig_valid)
    print("Not proven by this receipt:")
    for line in NOT_PROVEN:
        print(f"  {line}")


@app.command("verify-litellm-log")
def verify_litellm_log(
    path: str = typer.Argument(
        help="Path to the JSONL index written by AsqavSigningLogger."
    ),
    output: str = typer.Option(
        "text", "--output", "-o", help="Output format: text or json."
    ),
) -> None:
    """Verify every receipt in a litellm signing-log index, rolling up N/N.
    Prints ``verified N/N`` and exits non-zero if any receipt fails."""
    import json as json_mod

    from asqav import APIError, strict_json, verify_signature

    try:
        with open(path) as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    except OSError as exc:
        print(f"Error reading log: {exc}")
        raise typer.Exit(code=1) from exc

    total = 0
    verified = 0
    failures: list[dict[str, Any]] = []
    for lineno, raw in enumerate(lines, start=1):
        try:
            # Strict ingest (419): a duplicated member name fails the record.
            record = strict_json.loads(raw)
        except (json_mod.JSONDecodeError, strict_json.DuplicateMemberError,
                strict_json.UnsafeIntegerError) as exc:
            total += 1
            failures.append({"line": lineno, "reason": f"bad json: {exc}"})
            continue

        sig_id = record.get("signature_id")
        if not sig_id:
            # Lines without a signature_id are unsigned (no key at call time).
            continue

        total += 1
        try:
            result = verify_signature(sig_id)
        except APIError as exc:
            failures.append(
                {"line": lineno, "signature_id": sig_id, "reason": str(exc)}
            )
            continue
        if result.verified:
            verified += 1
        else:
            failures.append(
                {"line": lineno, "signature_id": sig_id, "reason": "not verified"}
            )

    if output == "json":
        print(
            json_mod.dumps(
                {"verified": verified, "total": total, "failures": failures},
                indent=2,
                default=str,
            )
        )
    else:
        print(f"verified {verified}/{total}")
        for f in failures:
            sid = f.get("signature_id", "?")
            print(f"  FAIL line {f['line']} {sid}: {f['reason']}")

    if verified != total or failures:
        raise typer.Exit(code=1)


def _load_json_arg(source: str, label: str) -> dict | None:
    """Load a JSON arg from a file path, stdin (`-`), or None when empty.
    Exits 1 with a `label`-prefixed message on a bad file or integer."""
    import json as json_mod

    from asqav import strict_json

    if not source:
        return None
    try:
        if source == "-":
            text = sys.stdin.read()
        else:
            with open(source) as f:
                text = f.read()
        return strict_json.loads(text)
    except (OSError, json_mod.JSONDecodeError, strict_json.DuplicateMemberError,
            strict_json.UnsafeIntegerError) as exc:
        print(f"Error reading {label}: {exc}")
        raise typer.Exit(code=1) from exc


def _build_sign_kwargs(
    *,
    compliance_mode: bool,
    policy_decision: str,
    action_ref: str,
    sandbox_state: str,
    iteration_id: str,
    risk_class: str,
    incident_class: str,
    issuer_id: str,
    receipt_type: str,
    reason: str,
    valid_seconds: int,
) -> dict:
    """Translate CLI flags into Agent.sign() kwargs.

    Empty-string options are dropped so the SDK falls back to its own
    defaults; non-empty values pass through 1:1.
    """
    kwargs: dict = {
        "compliance_mode": compliance_mode,
        "policy_decision": policy_decision,
    }
    optional = {
        "action_ref": action_ref,
        "sandbox_state": sandbox_state,
        "iteration_id": iteration_id,
        "risk_class": risk_class,
        "incident_class": incident_class,
        "issuer_id": issuer_id,
        "receipt_type": receipt_type,
        "reason": reason,
    }
    for key, value in optional.items():
        if value:
            kwargs[key] = value
    if valid_seconds > 0:
        kwargs["valid_seconds"] = valid_seconds
    return kwargs


def _build_sign_context(
    action_obj: dict | None,
    action_id: str,
    policy_artefact_obj: dict | None,
) -> dict | None:
    """Assemble the `context` dict the SDK consumes.

    Returns None when no fields are supplied so the SDK skips the kwarg.
    `_action_id` and `_policy_artefact` are reserved internal keys the
    SDK strips before serializing the canonical Action object.
    """
    context: dict | None = action_obj or None
    if action_id:
        context = {**(context or {}), "_action_id": action_id}
    if policy_artefact_obj is not None:
        context = {**(context or {}), "_policy_artefact": policy_artefact_obj}
    return context


def _print_sign_result_json(sig: Any) -> None:
    # Render the Signature as the documented JSON payload.
    import json as json_mod

    payload = {
        "signature_id": sig.signature_id,
        "action_id": sig.action_id,
        "algorithm": sig.algorithm,
        "verification_url": sig.verification_url,
        "signed_at": sig.timestamp,
        "policy_digest": sig.policy_digest,
        "policy_decision": sig.policy_decision,
        "compliance_mode": sig.compliance_mode,
        "receipt_type": sig.receipt_type,
        "action_ref": sig.action_ref,
        "issuer_id": sig.issuer_id,
        "previous_receipt_hash": sig.previous_receipt_hash,
        "anchor_status": (
            sig.bitcoin_anchor.status if sig.bitcoin_anchor else None
        ),
        "rfc3161_tsa": sig.rfc3161_tsa,
        "rfc3161_serial": sig.rfc3161_serial,
    }
    print(json_mod.dumps(payload, indent=2, default=str))


def _print_sign_result_text(sig: Any) -> None:
    # Render the Signature as human-readable text lines.
    print(f"signature_id: {sig.signature_id}")
    print(f"action_id:    {sig.action_id}")
    print(f"algorithm:    {sig.algorithm}")
    print(f"signed_at:    {sig.timestamp}")
    if sig.policy_digest:
        print(f"policy_digest: {sig.policy_digest}")
    if sig.compliance_mode:
        print("compliance_mode: True")
        if sig.receipt_type:
            print(f"receipt_type:  {sig.receipt_type}")
        if sig.action_ref:
            print(f"action_ref:    {sig.action_ref}")
        if sig.previous_receipt_hash:
            print(f"previous_receipt_hash: {sig.previous_receipt_hash}")
    if sig.bitcoin_anchor:
        print(f"anchor:       {sig.bitcoin_anchor.status}")
    print(f"verify_url:   {sig.verification_url}")


@app.command()
def sign(
    action_type: str = typer.Option(..., "--action-type", help="Action type, e.g. payment.wire_transfer."),
    action_id: str = typer.Option("", "--action-id", help="Stable client-side action id (the cloud allocates one when empty)."),
    agent_id: str = typer.Option(..., "--agent-id", help="Agent that signs the receipt."),
    compliance_mode: bool = typer.Option(
        False,
        "--compliance-mode/--no-compliance-mode",
        help="Emit the receipt under the IETF Compliance Receipts profile.",
    ),
    action_ref: str = typer.Option("", "--action-ref", help="`sha256:<hex>` over the canonical Action object. Auto-computed when omitted with --action-json."),
    action_json: str = typer.Option(
        "",
        "--action-json",
        help="Path to a JSON file or '-' for stdin. The SDK derives `action_ref` from the JCS bytes when --action-ref is empty.",
    ),
    sandbox_state: str = typer.Option("", "--sandbox-state", help="enabled|disabled|unavailable."),
    iteration_id: str = typer.Option("", "--iteration-id", help="Logical task iteration id (distinct from session_id)."),
    risk_class: str = typer.Option("", "--risk-class", help="low|medium|high|unknown."),
    incident_class: str = typer.Option("", "--incident-class", help="DORA RTS JC 2024-33 Annex II field 3.23: cybersecurity_related|process_failure|system_failure|external_event|payment_related|other."),
    issuer_id: str = typer.Option("", "--issuer-id", help="Legal entity issuing this receipt; overrides server resolution."),
    receipt_type: str = typer.Option(
        "protectmcp:decision",
        "--receipt-type",
        help="protectmcp:decision|protectmcp:restraint|protectmcp:lifecycle.",
    ),
    reason: str = typer.Option("", "--reason", help="Required when --policy-decision is deny|rate_limit."),
    policy_decision: str = typer.Option(
        "permit",
        "--policy-decision",
        help="permit|deny|rate_limit.",
    ),
    algorithm: str = typer.Option(
        "ml-dsa-65",
        "--algorithm",
        help="Signing algorithm: ml-dsa-65|ed25519|es256.",
    ),
    session_id: str = typer.Option("", "--session-id", help="Bind the record to an existing session."),
    valid_seconds: int = typer.Option(0, "--valid-seconds", help="Validity window in seconds (0 = no expiry)."),
    policy_artefact: str = typer.Option(
        "",
        "--policy-artefact",
        help="Path to a JSON file or '-' for stdin. The cloud retains it; the receipt's `policy_digest` is its content hash.",
    ),
    output: str = typer.Option("text", "--output", "-o", help="Output format: text or json."),
) -> None:
    """Issue a Compliance Receipt via the cloud `/agents/{id}/sign` route.
    Mirrors :py:meth:`asqav.Agent.sign`; each flag maps 1:1 to a kwarg."""
    _init_sdk()
    from asqav import Agent, APIError

    action_obj = _load_json_arg(action_json, "action JSON") or {}
    policy_artefact_obj = _load_json_arg(policy_artefact, "policy artefact")

    if policy_decision in {"deny", "rate_limit"} and not reason:
        print(
            "Error: --reason is required when --policy-decision is deny or rate_limit."
        )
        raise typer.Exit(code=1)

    try:
        agent = Agent.get(agent_id)
    except APIError as exc:
        print(f"Error fetching agent: {exc}")
        raise typer.Exit(code=1) from exc

    sign_kwargs = _build_sign_kwargs(
        compliance_mode=compliance_mode,
        policy_decision=policy_decision,
        action_ref=action_ref,
        sandbox_state=sandbox_state,
        iteration_id=iteration_id,
        risk_class=risk_class,
        incident_class=incident_class,
        issuer_id=issuer_id,
        receipt_type=receipt_type,
        reason=reason,
        valid_seconds=valid_seconds,
    )
    context = _build_sign_context(action_obj, action_id, policy_artefact_obj)

    if session_id:
        # Internal attribute the SDK consults when building the body.
        agent._session_id = session_id  # type: ignore[attr-defined]

    if algorithm and algorithm != getattr(agent, "algorithm", None):
        # Algorithm is bound server-side; surface a mismatch so callers see it.
        print(
            f"Warning: --algorithm={algorithm} differs from agent.algorithm="
            f"{agent.algorithm}. The cloud signs under the agent's algorithm."
        )

    try:
        sig = agent.sign(action_type, context=context, **sign_kwargs)
    except (APIError, ValueError) as exc:
        print(f"Error signing: {exc}")
        raise typer.Exit(code=1) from exc

    if output == "json":
        _print_sign_result_json(sig)
        return
    _print_sign_result_text(sig)


@app.command()
def replay(
    agent_id: str = typer.Argument(
        default="",
        help="Agent ID. Omit when using --bundle.",
    ),
    session_id: str = typer.Argument(
        default="",
        help="Session ID to replay. Omit when using --bundle.",
    ),
    bundle: str = typer.Option(
        "",
        "--bundle",
        "-b",
        help="Replay from a compliance bundle JSON file (offline).",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Print the timeline as JSON instead of a human-readable summary.",
    ),
    output: str = typer.Option(
        "",
        "--output",
        "-o",
        help="Write the timeline to FILE (JSON). Implies --json.",
    ),
) -> None:
    """Replay an agent's audit trail (asqav.replay / replay_from_bundle).
    Online: ``asqav replay AGENT SESSION``; offline: ``--bundle FILE``."""
    import json as json_mod

    if bundle:
        from asqav import ComplianceBundle, replay_from_bundle

        try:
            with open(bundle) as f:
                data = json_mod.load(f)
        except OSError as exc:
            print(f"Error reading bundle: {exc}")
            raise typer.Exit(code=1) from exc

        try:
            cb = ComplianceBundle(
                framework=data.get("framework", "unknown"),
                framework_metadata=data.get("framework_metadata", {}),
                generated_at=data.get("generated_at", ""),
                merkle_root=data.get("merkle_root", ""),
                receipt_count=data.get("receipt_count", 0),
                receipts=data.get("receipts", []),
                verification=data.get("verification", {}),
            )
            timeline = replay_from_bundle(cb)
        except Exception as exc:
            print(f"Error replaying bundle: {exc}")
            raise typer.Exit(code=1) from exc
    else:
        if not agent_id or not session_id:
            print(
                "Error: agent_id and session_id are required for online replay. "
                "Use --bundle to replay from a compliance bundle file."
            )
            raise typer.Exit(code=1)

        _init_sdk()

        from asqav import APIError
        from asqav import replay as replay_api

        try:
            timeline = replay_api(agent_id, session_id)
        except APIError as exc:
            print(f"Error: {exc}")
            raise typer.Exit(code=1) from exc

    if output:
        timeline.to_file(output)
        print(f"Wrote timeline to {output}")
        return

    if json_out:
        print(timeline.to_json())
        return

    # Human-readable: summary then color-coded steps.
    print(timeline.summary())

    if not timeline.chain_integrity:
        raise typer.Exit(code=1)


def _rows(data: Any) -> list[Any]:
    """Rows of a list answer; any other shape is an error, not an empty list."""
    try:
        return require_list(data)
    except AsqavResponseError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc


@agents_app.command("list")
def agents_list() -> None:
    # List all agents for your organization.
    _init_sdk()

    from asqav.client._transport import _get

    try:
        data = _get("/agents")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    agents = _rows(data.get("agents") if isinstance(data, dict) else data)
    if not agents:
        print("No agents found.")
        return

    for agent in agents:
        name = agent.get("name", "unknown")
        agent_id = agent.get("agent_id", "unknown")
        algorithm = agent.get("algorithm", "unknown")
        print(f"  {name} ({agent_id}) [{algorithm}]")


@agents_app.command("create")
def agents_create(name: str = typer.Argument(help="Name for the new agent.")) -> None:
    # Create a new agent.
    _init_sdk()

    import asqav

    try:
        agent = asqav.Agent.create(name)
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    print(f"Agent created: {agent.name} ({agent.agent_id})")
    print(f"Algorithm: {agent.algorithm}")
    print(f"Key ID: {agent.key_id}")


@agents_app.command("revoke")
def agents_revoke(
    agent_id: str = typer.Argument(help="Agent ID to revoke."),
    reason: str = typer.Option("manual", "--reason", help="Reason recorded in the audit trail."),
) -> None:
    # Revoke an agent's credentials. Irreversible.
    _init_sdk()
    from asqav import Agent, APIError

    try:
        agent = Agent.get(agent_id)
        agent.revoke(reason=reason)
    except APIError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"Revoked {agent_id}")


# === sessions commands ===


sessions_app = typer.Typer(
    name="sessions",
    help="List and end sessions.",
    no_args_is_help=True,
)
app.add_typer(sessions_app, name="sessions")


@sessions_app.command("list")
def sessions_list(
    limit: int = typer.Option(50, "--limit", help="Max sessions to return."),
    status: str = typer.Option("", "--status", help="Filter by session status."),
    agent_id: str = typer.Option("", "--agent", help="Filter by agent_id."),
) -> None:
    # List sessions for the current org.
    _init_sdk()
    from asqav import APIError, list_sessions

    try:
        kwargs: dict = {"limit": limit}
        if status:
            kwargs["status"] = status
        if agent_id:
            kwargs["agent_id"] = agent_id
        rows = list_sessions(**kwargs)
    except APIError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    if not rows:
        print("No sessions found.")
        return
    for s in rows:
        print(
            f"  {s.session_id}  agent={s.agent_id}  status={s.status}  "
            f"started={s.started_at}"
        )


@sessions_app.command("end")
def sessions_end(
    session_id: str = typer.Argument(help="Session to end."),
    status: str = typer.Option("completed", "--status", help="Final status."),
) -> None:
    # End a session by setting its status.
    _init_sdk()
    from asqav.client._transport import _patch

    try:
        _patch(f"/sessions/{_seg(session_id)}", {"status": status})
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"Session {session_id} -> {status}")


# === policies commands ===


policies_app = typer.Typer(
    name="policies",
    help="Manage organization policies.",
    no_args_is_help=True,
)
app.add_typer(policies_app, name="policies")


@policies_app.command("list")
def policies_list() -> None:
    # List all org policies.
    _init_sdk()
    from asqav.client._transport import _get

    try:
        data = _get("/policies")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    rows = _rows(data)
    if not rows:
        print("No policies defined.")
        return
    for p in rows:
        active = "active" if p.get("is_active") is True else "inactive"
        print(
            f"  {p.get('id', '?')}  {p.get('name', '?')}  "
            f"pattern={p.get('action_pattern', '*')}  "
            f"action={p.get('action', '?')}  [{active}]"
        )


@policies_app.command("create")
def policies_create(
    name: str = typer.Option(..., "--name", help="Policy name."),
    pattern: str = typer.Option("*", "--pattern", help="Action pattern (e.g. data:*)."),
    action: str = typer.Option(
        "block", "--action", help=f"One of: {', '.join(POLICY_ACTIONS)}."
    ),
) -> None:
    if action not in POLICY_ACTIONS:
        raise typer.BadParameter(f"--action must be one of {', '.join(POLICY_ACTIONS)}")
    _init_sdk()
    from asqav.client._transport import _post

    try:
        out = _post(
            "/policies",
            {"name": name, "action_pattern": pattern, "action": action, "is_active": True},
        )
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"Created policy {out.get('id', '?')}: {name}")


@policies_app.command("delete")
def policies_delete(policy_id: str = typer.Argument(help="Policy ID to delete.")) -> None:
    # Delete a policy.
    _init_sdk()
    from asqav.client._transport import _delete

    try:
        _delete(f"/policies/{_seg(policy_id)}")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"Deleted policy {policy_id}")


# === webhooks commands ===


webhooks_app = typer.Typer(
    name="webhooks",
    help="Manage outbound webhooks.",
    no_args_is_help=True,
)
app.add_typer(webhooks_app, name="webhooks")


@webhooks_app.command("list")
def webhooks_list() -> None:
    # List configured webhooks.
    _init_sdk()
    from asqav.client._transport import _get

    try:
        data = _get("/alerts/webhooks")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    rows = _rows(data)
    if not rows:
        print("No webhooks configured.")
        return
    for w in rows:
        events = ",".join(w.get("events", []) or [])
        print(f"  {w.get('id', '?')}  {w.get('url', '?')}  events=[{events}]")


@webhooks_app.command("events")
def webhooks_events() -> None:
    # List the alert types a webhook can subscribe to.
    _init_sdk()
    from asqav.client._transport import _get

    try:
        data = _get("/alerts/webhooks/event-types")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    for e in _rows(data):
        print(f"  {e.get('type', '?')}  {e.get('label', '')}")


@webhooks_app.command("create")
def webhooks_create(
    url: str = typer.Option(..., "--url", help="Webhook target URL (HTTPS)."),
    events: str = typer.Option(
        "*", "--events",
        help="Comma-separated alert types (see `asqav webhooks events`), or * for every type.",
    ),
) -> None:
    # Create a webhook subscription.
    _init_sdk()
    from asqav.client._transport import _post

    event_list = [e.strip() for e in events.split(",") if e.strip()]
    try:
        out = _post("/alerts/webhooks", {"url": url, "events": event_list})
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"Created webhook {out.get('id', '?')}: {url}")


@webhooks_app.command("delete")
def webhooks_delete(webhook_id: str = typer.Argument(help="Webhook ID.")) -> None:
    # Delete a webhook.
    _init_sdk()
    from asqav.client._transport import _delete

    try:
        _delete(f"/alerts/webhooks/{_seg(webhook_id)}")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"Deleted webhook {webhook_id}")


# === sync command ===


def _init_sdk() -> None:
    # Initialize SDK with an API key from the credential chain.
    import asqav

    api_key = resolve_api_key()
    if not api_key:
        print("Error: API key required. Run `asqav login` or set ASQAV_API_KEY.")
        raise typer.Exit(code=1)
    try:
        asqav.init(api_key=api_key)
    except ValueError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def sync() -> None:
    # Sync local queue to the Asqav API.
    _init_sdk()

    queue = _local_queue()
    pending = queue.count()

    if pending == 0:
        print("Queue is empty, nothing to sync.")
        return

    print(f"Syncing {pending} pending items...")

    def on_progress(item_id: str, success: bool, error: str | None) -> None:
        if success:
            print(f"  [ok] {item_id}")
        else:
            print(f"  [fail] {item_id}: {error}")

    result = queue.sync(on_progress=on_progress)

    synced = result["synced"]
    total = result["total"]
    print(f"\nSynced {synced}/{total} items.")

    if result["errors"]:
        print(f"\n{result['failed']} items failed and remain in queue.")
        for err in result["errors"]:
            print(f"  {err['id']}: {err['error']}")


# === queue subcommands ===


@queue_app.command("list")
def queue_list() -> None:
    # List pending items in the local queue.
    queue = _local_queue()
    items = queue.list_pending()

    if not items:
        print("Queue is empty.")
        return

    for item in items:
        item_id = item.get("id", "unknown")
        action = item.get("action_type", "unknown")
        agent = item.get("agent_id", "unknown")
        queued = item.get("queued_at", "unknown")
        print(f"  {item_id}  {action}  agent={agent}  queued={queued}")


@queue_app.command("count")
def queue_count() -> None:
    # Show number of pending items in the local queue.
    queue = _local_queue()
    n = queue.count()
    print(f"{n} pending items.")


# === quickstart command ===


@app.command()
def demo(
    port: int = typer.Option(3030, help="Port for the local dashboard."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open a browser."),
) -> None:
    """Run the local governance demo dashboard.

    Opens http://localhost:3030 with 4 pre-loaded scenarios (rm -rf,
    fintech wire transfer, k8s scale-to-zero, clinical lab order). No
    signup, no Docker, no API key required.
    """
    from asqav.demo import serve

    serve(port=port, open_browser=not no_browser)


#: Canonical first-receipt snippet; README, docs and dashboard print it too.
FIRST_RECEIPT_KEY_STEP = "export ASQAV_API_KEY=<paste your key here>"
FIRST_RECEIPT_SNIPPET = (
    "import asqav\n"
    "asqav.init()\n"
    'agent = asqav.Agent.create("my-first-agent")\n'
    'receipt = agent.sign("test", {"hello": "world"})\n'
    'print("Receipt:", receipt.verification_url)\n'
)


@app.command()
def quickstart() -> None:
    """Print the first-receipt steps and check your key. Writes no files.

    Shows a Python snippet that signs one action and prints its receipt URL,
    then the command that verifies it.
    """
    if resolve_api_key():
        typer.echo(typer.style("API key detected.", fg=typer.colors.GREEN, bold=True))
    else:
        typer.echo(
            typer.style(
                "ASQAV_API_KEY not set. Run `asqav login` or get one at https://asqav.com",
                fg=typer.colors.YELLOW,
                bold=True,
            )
        )
    typer.echo(f"API base: {resolve_api_base()}")

    typer.echo("\n--- 1. Set your key (or run `asqav login`) ---\n")
    typer.echo(FIRST_RECEIPT_KEY_STEP)
    typer.echo("\n--- 2. Sign your first receipt (save as first_receipt.py) ---\n")
    typer.echo(FIRST_RECEIPT_SNIPPET, nl=False)
    typer.echo("\n--- 3. Verify it (the id is the last part of the receipt URL) ---\n")
    typer.echo("asqav verify <signature_id>")

    typer.echo("\n--- Claude Code hook ---\n")
    typer.echo(
        "Sign harness hook events with the asqav hook CLI:\n"
        "  asqav hook posttool   # audit tool calls\n"
        "  asqav hook pretool    # gate tool calls\n"
        "See the hooks guide for wiring instructions."
    )

    typer.echo("\n--- Next steps ---\n")
    typer.echo("1. Check your setup:   asqav doctor")
    typer.echo("2. Scaffold a project: asqav init --write")


# === onboarding commands (login / whoami / status / init) ===


def _detect_framework() -> str:
    # Detect the project framework from dependency manifests in the cwd.
    from pathlib import Path

    for fname in ("requirements.txt", "pyproject.toml"):
        try:
            text = Path(fname).read_text(encoding="utf-8").lower()
        except OSError:
            continue
        for fw in ("litellm", "langchain", "openai", "anthropic"):
            if fw in text:
                return fw
    return "python"


def _onboarding_snippet(framework: str) -> str:
    # Canonical first-receipt snippet plus a governed function per framework.
    action = {
        "openai": "api:openai:chat",
        "anthropic": "api:anthropic:messages",
        "litellm": "api:litellm:completion",
        "langchain": "api:langchain:invoke",
    }.get(framework, "api:call")
    return (
        "# Key resolves from `asqav login` (or ASQAV_API_KEY)\n"
        + FIRST_RECEIPT_SNIPPET
        + "\n"
        "@asqav.secure\n"
        "def call_model(prompt: str) -> str:\n"
        '    return "..."  # your model call\n'
        "\n"
        f'agent.sign("{action}", {{"model": "gpt-4o"}})\n'
    )


def _resolve_key_source(explicit: str | None) -> tuple[str | None, str]:
    # Resolve an API key and report its source (arg/env/file/none).
    import os

    from asqav.credentials import load_credentials

    if explicit:
        return explicit, "arg"
    env_key = os.environ.get("ASQAV_API_KEY")
    if env_key:
        return env_key, "env"
    file_key = load_credentials().get("api_key")
    if isinstance(file_key, str) and file_key:
        return file_key, "file"
    return None, "none"


@app.command("login")
def login(
    api_key: str = typer.Option("", "--api-key", help="Asqav API key (prompted if omitted)."),
    api_base: str = typer.Option(
        "", "--api-base", help="API base URL to save; the SDK, CLI and doctor then use it."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing credentials file."),
) -> None:
    # Validate an API key and save it to ~/.asqav/credentials.
    from asqav.credentials import credentials_path, save_credentials

    if not api_key:
        api_key = typer.prompt("Asqav API key", hide_input=True)

    path = credentials_path()
    if path.exists() and not force:
        typer.echo(f"Error: {path} already exists. Re-run with --force to overwrite.")
        raise typer.Exit(code=1)

    import asqav
    from asqav.client._transport import _get

    base = api_base or None
    try:
        # Validate against the base being saved, not the file login replaces.
        asqav.init(api_key=api_key, base_url=resolve_api_base(base, use_file=False))
        _get("/agents")
    except Exception as exc:
        typer.echo(f"Error: key validation failed: {exc}")
        typer.echo("Nothing was saved.")
        raise typer.Exit(code=1)

    written = save_credentials(api_key, base)
    typer.echo(f"Saved API key to {written}")
    typer.echo("The SDK and CLI now pick it up automatically (no ASQAV_API_KEY needed).")


def _whoami_impl(api_key: str) -> None:
    key, source = _resolve_key_source(api_key or None)
    if key is None:
        typer.echo("No API key found (checked --api-key, ASQAV_API_KEY, ~/.asqav/credentials).")
        typer.echo("Run `asqav login` to save one.")
        raise typer.Exit(code=1)

    base = resolve_api_base()
    typer.echo(f"Key source: {source}")
    typer.echo(f"API base:   {base}")

    import asqav
    from asqav.client._transport import _get

    try:
        asqav.init(api_key=key, base_url=base)
        data = _get("/agents")
    except Exception as exc:
        typer.echo(f"Key rejected by API: {exc}")
        raise typer.Exit(code=1)

    agents = _rows(data.get("agents") if isinstance(data, dict) else data)
    typer.echo(f"Key valid. {len(agents)} agent(s) accessible.")


@app.command("whoami")
def whoami(
    api_key: str = typer.Option(
        "", "--api-key", help="API key (else ASQAV_API_KEY env, else ~/.asqav/credentials)."
    ),
) -> None:
    # Show which API key source is active and validate it against the API.
    _whoami_impl(api_key)


@app.command("status")
def status(
    api_key: str = typer.Option(
        "", "--api-key", help="API key (else ASQAV_API_KEY env, else ~/.asqav/credentials)."
    ),
) -> None:
    # Alias for `asqav whoami`.
    _whoami_impl(api_key)


def _verify_offline_init_demo(
    receipt: dict[str, Any], signature_b64: str, public_key_pem: bytes
) -> bool:
    import base64

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from asqav.canonicalize import canonicalize

    try:
        pub = serialization.load_pem_public_key(public_key_pem)
        if not isinstance(pub, Ed25519PublicKey):
            return False
        sig_bytes = base64.b64decode(signature_b64, validate=True)
        pub.verify(sig_bytes, canonicalize(receipt))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def _run_offline_init_demo(framework: str) -> dict[str, Any]:
    import base64
    import hashlib
    from datetime import datetime, timezone
    from uuid import uuid4

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from asqav.canonicalize import canonicalize
    from asqav.keys import generate_local_keypair

    kp = generate_local_keypair("ed25519")
    priv = serialization.load_pem_private_key(kp.private_key_pem, password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ValueError("generated key is not Ed25519")

    receipt: dict[str, Any] = {
        "receipt_id": f"rcpt_demo_{uuid4().hex[:12]}",
        "agent_name": "asqav-init-demo",
        "action_type": "asqav:init-demo",
        "context": {
            "framework": framework,
            "demo": True,
            "mode": "offline",
        },
        "signed_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "ed25519",
    }
    canonical_bytes = canonicalize(receipt)
    digest = f"sha256:{hashlib.sha256(canonical_bytes).hexdigest()}"
    signature_b64 = base64.b64encode(priv.sign(canonical_bytes)).decode("ascii")
    verified = _verify_offline_init_demo(receipt, signature_b64, kp.public_key_pem)
    pub_fingerprint = f"sha256:{hashlib.sha256(kp.public_key_pem).hexdigest()[:16]}"

    return {
        "receipt_id": receipt["receipt_id"],
        "action_type": receipt["action_type"],
        "algorithm": "ed25519",
        "digest": digest,
        "signature": signature_b64,
        "public_key_fingerprint": pub_fingerprint,
        "public_key_pem": kp.public_key_pem.decode("ascii"),
        "verified": verified,
        "verdict": "PASS" if verified else "FAIL",
        "receipt": receipt,
    }


@app.command("init")
def init_cmd(
    write: bool = typer.Option(False, "--write", help="Write the snippet to asqav_governance.py."),
    demo: bool = typer.Option(
        False,
        "--demo",
        help="Run a demo sign (offline Ed25519 cryptographic demo when no API key is set).",
    ),
    local: bool = typer.Option(
        False, "--local", help="Run the local Ed25519 cryptographic offline demo."
    ),
    json_out: bool = typer.Option(False, "--json", help="Print output as JSON."),
) -> None:
    # Print a ready-to-paste governance snippet for this project (non-invasive).
    import json as json_mod
    from pathlib import Path

    framework = _detect_framework()
    snippet = _onboarding_snippet(framework)
    written_file: str | None = None
    write_status: str | None = None

    if write:
        target = Path("asqav_governance.py")
        if target.exists():
            write_status = f"{target} already exists; leaving it untouched."
        else:
            target.write_text(snippet, encoding="utf-8")
            written_file = str(target)
            write_status = f"Wrote {target}"

    if not json_out:
        typer.echo(f"Detected framework: {framework}")
        typer.echo("")
        typer.echo(snippet)
        typer.echo("Hook wiring (Claude Code): asqav hook posttool   # audit tool calls")
        if write_status:
            typer.echo(f"\n{write_status}")

    if not demo and not local:
        if json_out:
            typer.echo(
                json_mod.dumps(
                    {
                        "mode": "snippet",
                        "framework": framework,
                        "written_file": written_file,
                        "snippet": snippet,
                    },
                    indent=2,
                )
            )
        return

    from asqav.credentials import resolve_api_key

    key = None if local else resolve_api_key()
    if key:
        import asqav

        try:
            agent = asqav.govern(api_key=key, agent_name="asqav-init-demo")
            sig = agent.sign("asqav:init-demo", {"label": "asqav init demo", "demo": True})
        except Exception as exc:
            typer.echo(f"\nDemo sign failed: {exc}")
            raise typer.Exit(code=1)
        sig_id = str(sig.signature_id)
        if json_out:
            typer.echo(
                json_mod.dumps(
                    {
                        "mode": "cloud",
                        "framework": framework,
                        "written_file": written_file,
                        "demo": {
                            "signature_id": sig_id,
                            "action_type": "asqav:init-demo",
                            "verified": True,
                        },
                        "next_steps": [
                            f"asqav verify {sig_id}",
                            "asqav audit-pack export --help",
                            "asqav audit-pack verify --help",
                        ],
                    },
                    indent=2,
                )
            )
        else:
            typer.echo(f"\nDemo signature: {sig_id}")
            typer.echo(f"Verify it: asqav verify {sig_id}")
        return

    try:
        offline = _run_offline_init_demo(framework)
    except (ValueError, ImportError) as exc:
        typer.echo(f"\nOffline demo failed: {exc}")
        raise typer.Exit(code=1) from exc

    next_steps = [
        "asqav login",
        "asqav audit-pack export --help",
        "asqav audit-pack verify --help",
    ]
    if json_out:
        typer.echo(
            json_mod.dumps(
                {
                    "mode": "offline",
                    "framework": framework,
                    "written_file": written_file,
                    "demo": offline,
                    "next_steps": next_steps,
                },
                indent=2,
            )
        )
    else:
        typer.echo("\nOffline cryptographic demo (no API key required):")
        typer.echo(
            f"  Status:     {offline['verdict']} (ephemeral Ed25519 signature verified locally)"
        )
        typer.echo(f"  Receipt:    {offline['receipt_id']}")
        typer.echo(f"  Action:     {offline['action_type']}")
        typer.echo(f"  Algorithm:  {offline['algorithm']}")
        typer.echo(f"  Digest:     {offline['digest']}")
        typer.echo(f"  Signature:  {offline['signature'][:32]}...")
        typer.echo(f"  Public key: {offline['public_key_fingerprint']}")
        typer.echo("\nNext steps:")
        typer.echo("  asqav login                       # authenticate for cloud sync")
        typer.echo("  asqav audit-pack export --help    # export auditor compliance proof packs")
        typer.echo("  asqav audit-pack verify --help    # verify auditor compliance proof packs")

    if not offline["verified"]:
        raise typer.Exit(code=1)


# === doctor command ===


@app.command()
def doctor() -> None:
    # Validate your governance setup.
    all_ok = True
    api_base = resolve_api_base()

    # Check 1: API key
    api_key = resolve_api_key()
    if api_key:
        typer.echo(
            typer.style("PASS", fg=typer.colors.GREEN, bold=True) + "  API key set"
        )
    else:
        typer.echo(
            typer.style("FAIL", fg=typer.colors.RED, bold=True)
            + "  ASQAV_API_KEY not set (run `asqav login`)"
        )
        all_ok = False

    typer.echo(
        typer.style("INFO", fg=typer.colors.BLUE, bold=True)
        + f"  API base: {api_base}"
    )

    # Check 2: API reachable
    ready = False
    if api_key:
        import asqav

        try:
            asqav.init(api_key=api_key, base_url=api_base)
            ready = True
            from asqav.client import health_check

            health_check()
            typer.echo(
                typer.style("PASS", fg=typer.colors.GREEN, bold=True)
                + "  API reachable"
            )
        except Exception as exc:
            typer.echo(
                typer.style("FAIL", fg=typer.colors.RED, bold=True)
                + f"  API unreachable: {exc}"
            )
            all_ok = False
    else:
        typer.echo(
            typer.style("SKIP", fg=typer.colors.YELLOW, bold=True)
            + "  API reachable (no key)"
        )

    # Check 2b: probe the stdlib path on /agents, /health passes with a bad join
    # A refused init keeps the default base, and the key must not go there
    if ready:
        from asqav import client as _probe_mod
        from asqav.client import APIError as _APIError

        try:
            _probe_mod._transport._urllib_request("GET", "/agents")
            typer.echo(
                typer.style("PASS", fg=typer.colors.GREEN, bold=True)
                + "  URL join preserves API base path (stdlib fallback)"
            )
        except _APIError as exc:
            if exc.status_code == 404:
                typer.echo(
                    typer.style("FAIL", fg=typer.colors.RED, bold=True)
                    + "  URL join drops the API base path. Real calls will "
                    "404. Upgrade the asqav package."
                )
            else:
                typer.echo(
                    typer.style("FAIL", fg=typer.colors.RED, bold=True)
                    + f"  stdlib fallback probe failed: {exc}"
                )
            all_ok = False
        except Exception as exc:
            typer.echo(
                typer.style("FAIL", fg=typer.colors.RED, bold=True)
                + f"  stdlib fallback probe failed: {exc}"
            )
            all_ok = False
    else:
        typer.echo(
            typer.style("SKIP", fg=typer.colors.YELLOW, bold=True)
            + "  URL join probe (client not set up)"
        )

    # Check 3: API edge accepts this client (catches the Cloudflare 403/1010
    # block that fails sign calls while the key-authed health check looks fine).
    import urllib.error
    import urllib.request

    from asqav._http import open_no_redirect, require_secure_url
    from asqav.client._transport import _join_url

    edge_url = _join_url(api_base, "/health")
    try:
        require_secure_url(edge_url)
        edge_req = urllib.request.Request(
            edge_url, headers={"User-Agent": USER_AGENT}, method="GET"
        )
        open_no_redirect(edge_req, timeout=10)
        typer.echo(
            typer.style("PASS", fg=typer.colors.GREEN, bold=True)
            + "  API edge accepts this client (sign path reachable)"
        )
    except ValueError as exc:
        typer.echo(
            typer.style("FAIL", fg=typer.colors.RED, bold=True)
            + f"  API edge probe refused: {exc}"
        )
        all_ok = False
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            typer.echo(
                typer.style("FAIL", fg=typer.colors.RED, bold=True)
                + "  API edge BLOCKED this client (HTTP 403). Sign calls will "
                "fail. The edge firewall rejected this client; upgrade the "
                "asqav package (older versions sent a blocked User-Agent) or "
                "check your network/proxy."
            )
        else:
            typer.echo(
                typer.style("FAIL", fg=typer.colors.RED, bold=True)
                + f"  API edge returned HTTP {exc.code} on {edge_url}"
            )
        all_ok = False
    except Exception as exc:
        typer.echo(
            typer.style("FAIL", fg=typer.colors.RED, bold=True)
            + f"  API edge unreachable: {exc}"
        )
        all_ok = False

    # Check 4: SDK version
    typer.echo(
        typer.style("INFO", fg=typer.colors.BLUE, bold=True)
        + f"  SDK version: {__version__}"
    )

    if all_ok:
        typer.echo(
            "\n" + typer.style("All checks passed.", fg=typer.colors.GREEN)
        )
    else:
        typer.echo(
            "\n"
            + typer.style("Some checks failed. See above.", fg=typer.colors.RED)
        )
        raise typer.Exit(code=1)


@queue_app.command("clear")
def queue_clear(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    # Clear all pending items from the local queue.
    queue = _local_queue()
    n = queue.count()

    if n == 0:
        print("Queue is already empty.")
        return

    if not yes:
        confirm = typer.confirm(f"Delete {n} pending items?")
        if not confirm:
            print("Cancelled.")
            raise typer.Exit()

    deleted = queue.clear()
    print(f"Cleared {deleted} items.")


# === preflight command (wraps Agent.preflight) ===


@app.command()
def preflight(
    agent_id: str = typer.Argument(help="Agent ID to check."),
    action_type: str = typer.Argument(help="Action to evaluate (e.g. data:read)."),
    json_out: bool = typer.Option(False, "--json", help="Print result as JSON."),
) -> None:
    """Run a pre-flight check (revocation + suspension + policy) for an action.

    Wraps Agent.get(agent_id).preflight(action_type). Exits non-zero when the
    action is blocked, so it works as a gate in shell pipelines.
    """
    import json as json_mod

    _init_sdk()
    from asqav import Agent, APIError

    try:
        agent = Agent.get(agent_id)
        result = agent.preflight(action_type)
    except APIError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    if json_out:
        print(json_mod.dumps({
            "cleared": result.cleared,
            "agent_active": result.agent_active,
            "policy_allowed": result.policy_allowed,
            "reasons": result.reasons,
            "explanation": result.explanation,
        }, indent=2))
    else:
        verdict = (
            typer.style("CLEARED", fg=typer.colors.GREEN, bold=True)
            if result.cleared
            else typer.style("BLOCKED", fg=typer.colors.RED, bold=True)
        )
        typer.echo(f"{verdict}  {result.explanation or action_type}")
        for reason in result.reasons:
            typer.echo(f"  - {reason}")

    if not result.cleared:
        raise typer.Exit(code=1)


# === budget commands (wraps BudgetTracker) ===


@budget_app.command("check")
def budget_check(
    agent_id: str = typer.Option(..., "--agent-id", help="Agent ID."),
    limit: float = typer.Option(..., "--limit", help="Budget ceiling."),
    estimated_cost: float = typer.Option(
        ..., "--estimated-cost", help="Cost of the pending action."
    ),
    current_spend: float = typer.Option(0.0, "--current-spend", help="Cumulative spend so far."),
    currency: str = typer.Option("USD", "--currency", help="Currency code."),
    json_out: bool = typer.Option(False, "--json", help="Print result as JSON."),
) -> None:
    """Pure-math check: would estimated_cost push current_spend past limit?

    Stateless. The CLI runs the same arithmetic as BudgetTracker.check() with
    the spend you supply. For server-side enforcement use 'asqav budget record'.
    """
    import json as json_mod

    _init_sdk()
    from asqav import Agent, BudgetTracker

    agent = Agent.get(agent_id)
    tracker = BudgetTracker(agent, limit=limit, currency=currency)
    tracker._spend = float(current_spend)
    result = tracker.check(estimated_cost)

    if json_out:
        print(json_mod.dumps({
            "allowed": result.allowed,
            "current_spend": result.current_spend,
            "limit": result.limit,
            "remaining": result.remaining,
            "reason": result.reason,
        }, indent=2))
    else:
        verdict = (
            typer.style("ALLOWED", fg=typer.colors.GREEN, bold=True)
            if result.allowed
            else typer.style("DENIED", fg=typer.colors.RED, bold=True)
        )
        typer.echo(f"{verdict}  remaining={result.remaining:.4f} {currency}")
        if result.reason:
            typer.echo(f"  reason: {result.reason}")

    if not result.allowed:
        raise typer.Exit(code=1)


@budget_app.command("record")
def budget_record(
    agent_id: str = typer.Option(..., "--agent-id", help="Agent ID."),
    action_type: str = typer.Option(..., "--action", help="Action being recorded."),
    actual_cost: float = typer.Option(..., "--actual-cost", help="Realized cost."),
    limit: float = typer.Option(..., "--limit", help="Budget ceiling for the signed payload."),
    current_spend: float = typer.Option(
        0.0, "--current-spend", help="Cumulative spend prior to this record."
    ),
    currency: str = typer.Option("USD", "--currency", help="Currency code."),
) -> None:
    """Sign a spend record on the server (tamper-evident).

    Wraps BudgetTracker.record(). The signed payload includes cost, currency,
    cumulative spend after the record, and the configured limit.
    """
    _init_sdk()
    from asqav import Agent, APIError, BudgetTracker

    try:
        agent = Agent.get(agent_id)
        tracker = BudgetTracker(agent, limit=limit, currency=currency)
        tracker._spend = float(current_spend)
        sig = tracker.record(action_type, actual_cost=actual_cost)
    except APIError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    typer.echo(f"signature_id: {sig.signature_id}")
    typer.echo(f"action_id:    {sig.action_id}")
    typer.echo(f"verify_url:   {sig.verification_url}")


# === approve command (wraps approve_action) ===


@app.command()
def approve(
    session_id: str = typer.Argument(help="Signing session to approve."),
    entity_id: str = typer.Argument(help="Entity providing approval."),
    json_out: bool = typer.Option(False, "--json", help="Print result as JSON."),
) -> None:
    # Approve a pending signing-action session. Wraps asqav.approve_action().
    import json as json_mod

    _init_sdk()
    from asqav import APIError, approve_action

    try:
        result = approve_action(session_id=session_id, entity_id=entity_id)
    except APIError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    if json_out:
        print(json_mod.dumps({
            "session_id": result.session_id,
            "entity_id": result.entity_id,
            "signatures_collected": result.signatures_collected,
            "approvals_required": result.approvals_required,
            "status": result.status,
            "approved": result.approved,
        }, indent=2))
    else:
        progress = f"{result.signatures_collected}/{result.approvals_required}"
        verdict = (
            typer.style("APPROVED", fg=typer.colors.GREEN, bold=True)
            if result.approved
            else typer.style("PENDING", fg=typer.colors.YELLOW, bold=True)
        )
        typer.echo(f"{verdict}  {progress} signatures, status={result.status}")


# === compliance commands (wraps export_bundle) ===


audit_pack_app = typer.Typer(
    name="audit-pack",
    help="Audit Pack export and policy_digest resolution (IETF profile).",
    no_args_is_help=True,
)
app.add_typer(audit_pack_app, name="audit-pack")


@audit_pack_app.command("export")
def audit_pack_export(
    start: str = typer.Option(..., "--start", help="Window start, ISO 8601 (UTC)."),
    end: str = typer.Option(..., "--end", help="Window end, ISO 8601 (UTC). Half-open."),
    organization_id: str = typer.Option(
        "",
        "--organization-id",
        help="Defaults to the caller's org. Cross-org export requires admin scopes.",
    ),
    only_compliance: bool = typer.Option(
        True,
        "--only-compliance/--no-only-compliance",
        help="When true (default), only IETF Compliance Receipts are exported.",
    ),
    include_signed_bytes: bool = typer.Option(
        False,
        "--include-signed-bytes",
        help="Include each receipt's signed bytes so the pack's signatures can be verified. "
        "Off by default: the pack then carries digests only and no signature in it is checkable.",
    ),
    output_file: str = typer.Option(
        ..., "--output-file", help="Path to write the signed bundle JSON."
    ),
) -> None:
    """Export a signed Audit Pack bundle for receipts in [start, end).
    Signed bytes are withheld unless ``--include-signed-bytes``."""
    import json as json_mod

    _init_sdk()
    from asqav.client._transport import _post

    body: dict = {
        "start": start,
        "end": end,
        "only_compliance": only_compliance,
        "include_signed_bytes": include_signed_bytes,
    }
    if organization_id:
        body["organization_id"] = organization_id

    try:
        bundle = _post("/audit-pack/export", body)
    except Exception as exc:
        print(f"Error exporting audit pack: {exc}")
        raise typer.Exit(code=1) from exc

    try:
        with open(output_file, "w") as f:
            json_mod.dump(bundle, f, indent=2, default=str)
    except OSError as exc:
        print(f"Error writing bundle: {exc}")
        raise typer.Exit(code=1) from exc

    count = bundle.get("receipt_count", "?")
    digest = bundle.get("bundle_digest", "?")
    print(f"wrote {count} receipts to {output_file}")
    print(f"bundle_digest: {digest}")
    print(f"algorithm:     {bundle.get('bundle_signature_algorithm', '?')}")


def _offline_headline(report: dict) -> str:
    from asqav.verifier import pack_verify

    if report["status"] == pack_verify.SELF_CONSISTENT:
        return pack_verify.SELF_CONSISTENT_LABEL
    return report["status"].replace("_", " ")


def _print_offline_trust(report: dict) -> None:
    trust, bundle = report["trust"], report["bundle"]
    print(f"  keys:    {trust['keys']} ({trust['key_count']} keys), TSA keys: {trust['tsa_keys']}")
    if bundle.get("key_thumbprint"):
        print(f"  bundle key: {bundle['key_thumbprint']}")
    if not trust["anchored"]:
        print("  trust:   the keys and any TSA material are self-asserted by the pack; pass --jwks")
    if trust["tsa_carried_not_trusted"]:
        print("  tsa:     TSA entries carried in the pack are not used as roots; pass --tsa-key")


def _print_offline_report(report: dict) -> None:
    marks = {"verified": "  ok", "not_verifiable_offline": "skip", "invalid": "FAIL"}
    pack, summary = report["pack"], report["summary"]
    print("Asqav Audit Pack offline verification")
    print(f"  pack:    {pack.get('organization_id')} {pack.get('start')} .. {pack.get('end')}")
    _print_offline_trust(report)
    bundle = report["bundle"]
    print(f"  [{marks[bundle['status']]}] bundle   {bundle['reason']}")
    for r in report["receipts"]:
        label = r["status"].replace("_", " ")
        detail = f": {'; '.join(r['reasons'])}" if r["reasons"] else ""
        print(f"  [{marks[r['status']]}] {r.get('signature_id') or '?'}  {label}{detail}")
        checked = [f"{k}: {r[k]}" for k in ("signature", "chain") if r.get(k)]
        for line in checked + [f"info: {n}" for n in r["notes"]]:
            print(f"         {line}")
    print(
        f"\n  => {_offline_headline(report)}: {summary['verified']}/{summary['total']} verified, "
        f"{summary['not_verifiable_offline']} not verifiable offline, {summary['invalid']} invalid"
    )


def _audit_pack_verify_offline(
    bundle: str, output: str, jwks: str, tsa_key: list[str], bitcoin_headers: str
) -> None:
    import json as json_mod

    from asqav.verifier import pack_verify
    from asqav.verifier import verify_receipt as vr

    try:
        pack = vr._load(bundle)
        key_set = vr._load(jwks) if jwks else None
        headers = vr._load(bitcoin_headers) if bitcoin_headers else None
        tsa_keys = vr._load_tsa_keys(tsa_key)
    except vr.VerifierInputError as exc:
        print(f"Error reading input: {exc}")
        raise typer.Exit(code=1) from exc
    report = pack_verify.verify_pack(
        pack, jwks=key_set, tsa_keys=tsa_keys, bitcoin_headers=headers
    )
    if output == "json":
        print(json_mod.dumps(report, indent=2, default=str))
    else:
        _print_offline_report(report)
    raise typer.Exit(code=report["exit_code"])


@audit_pack_app.command("verify")
def audit_pack_verify(
    bundle: str = typer.Argument(
        help="Path to a bundle JSON file, or '-' to read it from stdin."
    ),
    output: str = typer.Option(
        "text", "--output", "-o", help="Output format: text or json."
    ),
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Verify on this machine with no network: every receipt, the chains and the "
        "bundle signature. Without --jwks the pack vouches for itself and cannot exit 0.",
    ),
    jwks: str = typer.Option(
        "", "--jwks", help="With --offline: a key set you kept; the only source of key trust."
    ),
    tsa_key: list[str] = typer.Option(
        [],
        "--tsa-key",
        help="With --offline: the TSA's own signing certificate or key, not a root CA "
        "(repeatable); TSA material inside the pack is never trusted.",
    ),
    bitcoin_headers: str = typer.Option(
        "",
        "--bitcoin-headers",
        help="With --offline: JSON map of block height to merkle_root and time.",
    ),
) -> None:
    """Verify an Audit Pack bundle through the API or with --offline.
    Exits non-zero on a bad signature; --offline exits 0 only with --jwks."""
    if offline:
        _audit_pack_verify_offline(bundle, output, jwks, tsa_key, bitcoin_headers)
        return
    _audit_pack_verify_cloud(bundle, output)


def _audit_pack_verify_cloud(bundle: str, output: str) -> None:
    import json as json_mod

    if bundle == "-":
        try:
            bundle_obj = json_mod.loads(sys.stdin.read())
        except json_mod.JSONDecodeError as exc:
            print(f"Error reading bundle from stdin: {exc}")
            raise typer.Exit(code=1) from exc
    else:
        try:
            with open(bundle) as f:
                bundle_obj = json_mod.load(f)
        except (OSError, json_mod.JSONDecodeError) as exc:
            print(f"Error reading bundle: {exc}")
            raise typer.Exit(code=1) from exc

    _init_sdk()
    from asqav.client._transport import _post

    try:
        report = _post("/audit-pack/verify", {"bundle": bundle_obj})
    except Exception as exc:
        print(f"Error verifying audit pack: {exc}")
        raise typer.Exit(code=1) from exc

    sig_valid = report.get("bundle_signature_valid") is True

    if output == "json":
        print(json_mod.dumps(report, indent=2, default=str))
    else:
        _print_cloud_report(report, sig_valid)

    if not sig_valid:
        raise typer.Exit(code=1)


def _print_cloud_report(report: dict, sig_valid: bool) -> None:
    verdict = (
        typer.style("VALID", fg=typer.colors.GREEN, bold=True)
        if sig_valid
        else typer.style("INVALID", fg=typer.colors.RED, bold=True)
    )
    typer.echo(f"bundle signature: {verdict}")
    print(f"bundle_digest:  {report.get('bundle_digest', '?')}")
    print(f"receipt_count:  {report.get('receipt_count', '?')}")
    print(f"report_signed:  {report.get('report_signature_algorithm', '?')}")
    regimes = report.get("regimes_summary") or {}
    if regimes:
        joined = ", ".join(f"{k}={v}" for k, v in sorted(regimes.items()))
        print(f"regimes:        {joined}")
    bad = [
        r
        for r in (report.get("per_receipt") or [])
        if r.get("signature_valid") is not True
    ]
    if bad:
        print(f"failed receipts: {len(bad)}")
        for r in bad[:10]:
            print(f"  - {r.get('record_id', '?')}")


@audit_pack_app.command("policy")
def audit_pack_policy(
    digest: str = typer.Argument(
        help="`sha256:<hex>` digest, or 64-hex (the prefix is added)."
    ),
    output: str = typer.Option(
        "json", "--output", "-o", help="Output format: json or text."
    ),
) -> None:
    """Resolve a `policy_digest` to the retained policy artefact JSON.

    Calls GET `/audit-pack/policy/{digest}`. The receipt's `policy_digest`
    is `sha256:<hex>` over the canonical artefact JSON; this command
    fetches the artefact so a verifier can rederive the digest offline.
    """
    import json as json_mod

    _init_sdk()
    from asqav.client._sign_checks import _SHA256_HEX_RE
    from asqav.client._transport import _get

    if not digest.startswith("sha256:"):
        digest = "sha256:" + digest.lower()
    if not _SHA256_HEX_RE.fullmatch(digest):
        print(
            "Error: digest must be `sha256:<64-hex>` or a bare 64-hex string."
        )
        raise typer.Exit(code=1)

    try:
        data = _get(f"/audit-pack/policy/{digest}")
    except Exception as exc:
        print(f"Error fetching artefact: {exc}")
        raise typer.Exit(code=1) from exc

    if output == "text":
        print(f"digest:          {data.get('digest', '?')}")
        print(f"organization_id: {data.get('organization_id', '?')}")
        print(f"agent_id:        {data.get('agent_id', '?')}")
        print(f"action_type:     {data.get('action_type', '?')}")
        print(f"created_at:      {data.get('created_at', '?')}")
        print("--- artefact ---")
        print(json_mod.dumps(data.get("artefact", {}), indent=2))
    else:
        print(json_mod.dumps(data, indent=2, default=str))


# === archive sync command (761: customer-held receipt copies) ===


archive_app = typer.Typer(
    name="archive",
    help="Sync signed receipt pages to customer-held storage.",
    no_args_is_help=True,
)
app.add_typer(archive_app, name="archive")


def _parse_s3_url(url):
    """Split s3://bucket/prefix into (bucket, prefix); usage error out."""
    if not url.startswith("s3://"):
        raise typer.BadParameter("S3 URL must look like s3://bucket/prefix.")
    rest = url[len("s3://"):].strip("/")
    if not rest:
        raise typer.BadParameter("S3 URL must look like s3://bucket/prefix.")
    bucket, _, prefix = rest.partition("/")
    if not bucket:
        raise typer.BadParameter("S3 URL must look like s3://bucket/prefix.")
    return bucket, prefix.strip("/")


def _s3_key(dest, name):
    """Prefix a page or cursor object name inside the customer bucket."""
    return f"{dest[1]}/{name}" if dest[1] else name


def _read_s3_cursor(s3_client, dest):
    """Resume from the bucket cursor object; missing bucket aborts."""
    from botocore.exceptions import ClientError as ClientError_mod

    try:
        obj = s3_client.get_object(Bucket=dest[0], Key=_s3_key(dest, "cursor"))
        return int(obj["Body"].read().decode("utf-8").strip() or 0)
    except ClientError_mod as exc:
        if exc.response.get("Error", {}).get("Code") == "NoSuchKey":
            return 0
        print(f"Error reading S3 cursor: {exc}")
        raise typer.Exit(code=1)


def _s3_page_identical(s3_client, dest, cursor, body):
    """True when the stored terminal page already holds these bytes."""
    from botocore.exceptions import ClientError as ClientError_mod

    try:
        obj = s3_client.get_object(
            Bucket=dest[0], Key=_s3_key(dest, f"page-{cursor}.json")
        )
    except ClientError_mod as exc:
        if exc.response.get("Error", {}).get("Code") == "NoSuchKey":
            return False
        print(f"Error reading S3 page: {exc}")
        raise typer.Exit(code=1)
    return obj["Body"].read() == body


def _put_s3_page(s3_client, dest, cursor, body, retain_until):
    """Store one verified page under Object Lock (WORM, customer bucket)."""
    s3_client.put_object(
        Bucket=dest[0],
        Key=_s3_key(dest, f"page-{cursor}.json"),
        Body=body,
        ContentType="application/json",
        ObjectLockMode="COMPLIANCE",
        ObjectLockRetainUntilDate=retain_until,
    )


def _put_s3_cursor(s3_client, dest, cursor):
    """Overwrite the bucket cursor so a re-run resumes without gaps."""
    s3_client.put_object(
        Bucket=dest[0], Key=_s3_key(dest, "cursor"), Body=str(cursor).encode("utf-8")
    )


def _verify_archive_page(page: dict) -> bytes:
    """Check a server archive page digest + signature offline.
    Raises ValueError on anything missing, mismatched or unverifiable."""
    import base64 as base64_mod
    import hashlib as hashlib_mod

    from asqav._jcs import canonical_json as _canonical_json
    from asqav.verifier.verify_receipt import verify_signature

    envelope = {
        "organization_id": page.get("organization_id", ""),
        "request": page.get("page_request", {}),
        "window": page.get("id_window", {}),
        "next_cursor": page.get("next_cursor"),
        "has_more": page.get("has_more", False),
        "receipts": page.get("receipts", []),
    }
    page_bytes = _canonical_json(envelope)
    expect = "sha256:" + hashlib_mod.sha256(page_bytes).hexdigest()
    if expect != page.get("page_digest", ""):
        raise ValueError("page digest mismatch")
    try:
        public_key = base64_mod.b64decode(page.get("page_public_key", ""))
        signature = base64_mod.b64decode(page.get("page_signature", ""))
    except Exception as exc:
        raise ValueError(f"page key/signature undecodable: {exc}") from exc
    verdict, reason = verify_signature(
        public_key, page_bytes, signature, page.get("page_signature_algorithm", "")
    )
    if verdict != "PASS":
        raise ValueError(f"page signature {verdict}: {reason}")
    return page_bytes


@archive_app.command("sync")
def archive_sync(
    out: str = typer.Option(
        ..., "--out", help="Directory for page files (customer storage)."
    ),
    cursor_file: str = typer.Option(
        "", "--cursor-file", help="Resume cursor path (default <out>/cursor)."
    ),
    limit: int = typer.Option(100, "--limit", min=1, max=500),
    agent_id: str = typer.Option("", "--agent-id"),
    only_compliance: bool = typer.Option(True, "--only-compliance/--no-only-compliance"),
    s3: str = typer.Option("", "--s3", help="S3 URL for pages (s3://bucket/prefix)."),
    s3_endpoint_url: str = typer.Option("", "--s3-endpoint-url", help="Local S3 store URL."),
    retention_days: int = typer.Option(30, "--retention-days", min=1),
) -> None:
    """Sync signed archive pages to a directory and optionally S3.

    Each page digest is re-derived before writing, so tampering aborts
    the sync; re-running resumes from the saved cursor without gaps.
    """
    import datetime as datetime_mod
    import json as json_mod
    import os as os_mod

    _init_sdk()
    from asqav.client._transport import _get

    dest = _parse_s3_url(s3) if s3 else None
    s3_client = None
    if dest is not None:
        try:
            import boto3 as boto3_mod
        except ImportError:
            print("S3 sync needs boto3: pip install asqav[s3].")
            raise typer.Exit(code=1)
        s3_client = boto3_mod.client("s3", endpoint_url=s3_endpoint_url or None)
    out_dir = os_mod.path.abspath(out)
    os_mod.makedirs(out_dir, exist_ok=True)
    cursor_path = cursor_file or os_mod.path.join(out_dir, "cursor")
    cursor = 0
    if os_mod.path.exists(cursor_path):
        with open(cursor_path) as f:
            cursor = int(f.read().strip() or 0)
    elif s3_client is not None:
        cursor = _read_s3_cursor(s3_client, dest)
    total = 0
    while True:
        path = f"/audit-pack/archive?cursor={cursor}&limit={limit}"
        if agent_id:
            path += f"&agent_id={agent_id}"
        if not only_compliance:
            path += "&only_compliance=false"
        try:
            page = _get(path)
        except Exception as exc:
            print(f"Error fetching archive page: {exc}")
            raise typer.Exit(code=1) from exc
        receipts = page.get("receipts", [])
        try:
            _verify_archive_page(page)
        except ValueError as exc:
            print(f"Archive page at cursor {cursor} rejected: {exc}; aborting.")
            raise typer.Exit(code=1) from exc
        body = json_mod.dumps(page, indent=2, default=str).encode("utf-8")
        unchanged = (
            not page.get("has_more")
            and s3_client is not None
            and _s3_page_identical(s3_client, dest, cursor, body)
        )
        if not unchanged:
            with open(os_mod.path.join(out_dir, f"page-{cursor}.json"), "wb") as f:
                f.write(body)
            if s3_client is not None:
                retain = datetime_mod.datetime.now(datetime_mod.timezone.utc)
                retain += datetime_mod.timedelta(days=retention_days)
                _put_s3_page(s3_client, dest, cursor, body, retain)
        total += len(receipts)
        if not page.get("has_more"):
            break
        cursor = page.get("next_cursor")
        if cursor is None:
            print("Archive page is missing next_cursor; aborting.")
            raise typer.Exit(code=1)
        with open(cursor_path, "w") as f:
            f.write(str(cursor))
        if s3_client is not None:
            _put_s3_cursor(s3_client, dest, cursor)
    where = f"s3://{dest[0]}/{dest[1]}" if dest else out_dir
    print(f"synced {total} receipts to {where}")


# === payloads erase command (P4: GDPR right-to-erasure) ===


payloads_app = typer.Typer(
    name="payloads",
    help="Erase persisted payloads (P4: GDPR / UK-GDPR right-to-erasure).",
    no_args_is_help=True,
)
app.add_typer(payloads_app, name="payloads")


@payloads_app.command("erase")
def payloads_erase(
    signature_id: str = typer.Argument(help="Signature whose payload bytes are erased."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Erase the persisted JSON payload for a signature record (idempotent).
    Calls DELETE `/signatures/payloads/{signature_id}`; stays verifiable."""
    if not yes:
        ok = typer.confirm(
            f"Erase payload for {signature_id}? Verification stays intact, "
            f"but the JSON payload becomes a tombstone."
        )
        if not ok:
            print("Cancelled.")
            raise typer.Exit()

    _init_sdk()
    from asqav.client._transport import _delete

    try:
        _delete(f"/signatures/payloads/{_seg(signature_id)}")
    except Exception as exc:
        print(f"Error erasing payload: {exc}")
        raise typer.Exit(code=1) from exc

    print(f"Payload erased for {signature_id}.")
    print("Tombstone written; signature remains cryptographically verifiable.")


# === session-token (admin/owner) routes ===


def _session_request(
    method: str,
    path: str,
    data: dict | None = None,
) -> Any:
    """Call an admin/owner route authenticated by a dashboard JWT.
    Reads `ASQAV_SESSION_TOKEN`; exits 1 if unset; returns the JSON body."""
    import json as json_mod
    import os
    import urllib.error
    import urllib.request

    token = os.environ.get("ASQAV_SESSION_TOKEN")
    if not token:
        print(
            "Error: ASQAV_SESSION_TOKEN env var is required. This route is "
            "admin/owner-scoped and needs a dashboard session token (JWT), "
            "not an agent API key."
        )
        raise typer.Exit(code=1)

    from asqav._http import open_no_redirect
    from asqav.client._transport import _join_url

    base = resolve_api_base()
    url = _join_url(base, path)
    _require_secure(url)
    body = json_mod.dumps(data).encode("utf-8") if data is not None else b"{}"
    req = urllib.request.Request(
        url,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        data=body if method in {"POST", "PATCH", "PUT", "DELETE"} else None,
    )
    try:
        raw = open_no_redirect(req, timeout=30).decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        print(f"HTTP {exc.code} from {path}: {detail}")
        raise typer.Exit(code=1) from exc
    except urllib.error.URLError as exc:
        print(f"Network error: {exc}")
        raise typer.Exit(code=1) from exc

    if not raw:
        return None
    try:
        return json_mod.loads(raw)
    except json_mod.JSONDecodeError:
        return raw


# === org settings (compliance_mode_strict) + emergency halt ===


org_app = typer.Typer(
    name="org",
    help="Organization-level settings.",
    no_args_is_help=True,
)
app.add_typer(org_app, name="org")


@org_app.command("halt")
def org_halt(
    org_id: str = typer.Argument(help="Organization ID to halt."),
    reason: str = typer.Option(
        "", "--reason", help="Admin note recorded with the active halt (audit trail)."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Raise the org-wide emergency halt (kill-switch).
    POST `/orgs/{org_id}/emergency-halt`; new signs fail closed until resume."""
    if not yes:
        ok = typer.confirm(
            f"Halt org {org_id}? Every new sign and countersign will fail "
            f"closed with 403 until you run `asqav org resume`."
        )
        if not ok:
            print("Cancelled.")
            raise typer.Exit()

    body: dict = {}
    if reason:
        body["reason"] = reason
    out = _session_request("POST", f"/orgs/{_seg(org_id)}/emergency-halt", body)

    print(f"Emergency halt RAISED for org {org_id}.")
    if isinstance(out, dict):
        if out.get("emergency_halt_at"):
            print(f"halted_at: {out['emergency_halt_at']}")
        if out.get("emergency_halt_reason"):
            print(f"reason:    {out['emergency_halt_reason']}")


@org_app.command("resume")
def org_resume(
    org_id: str = typer.Argument(help="Organization ID to resume."),
) -> None:
    """Lift the org-wide emergency halt so signing resumes.

    Calls POST `/orgs/{org_id}/emergency-halt/deactivate`. This route is
    never gated by the halt flag, so an org can always lift its own halt
    (no self-lockout). Admin/owner-scoped via `ASQAV_SESSION_TOKEN`.
    """
    out = _session_request("POST", f"/orgs/{_seg(org_id)}/emergency-halt/deactivate", {})
    print(f"Emergency halt LIFTED for org {org_id}. Signing resumes.")
    if isinstance(out, dict) and out.get("emergency_halt") is False:
        print("server confirms: emergency_halt=False")


@org_app.command("set-compliance-strict")
def org_set_compliance_strict(
    org_id: str = typer.Argument(help="Organization ID to update."),
    enable: bool = typer.Option(False, "--enable", help="Turn strict mode on."),
    disable: bool = typer.Option(False, "--disable", help="Turn strict mode off."),
) -> None:
    """Toggle per-org `compliance_mode_strict`.
    PATCH `/orgs/{org_id}`; unflagged sign requests then get HTTP 412."""
    if enable == disable:
        print("Error: pass exactly one of --enable or --disable.")
        raise typer.Exit(code=1)

    _init_sdk()
    from asqav.client._transport import _patch

    body = {"compliance_mode_strict": bool(enable)}
    try:
        out = _patch(f"/orgs/{_seg(org_id)}", body)
    except Exception as exc:
        print(f"Error updating organization: {exc}")
        raise typer.Exit(code=1) from exc

    state = "enabled" if enable else "disabled"
    print(f"compliance_mode_strict {state} for org {org_id}.")
    if isinstance(out, dict) and "compliance_mode_strict" in out:
        print(f"server confirms: compliance_mode_strict={out['compliance_mode_strict']}")


# === keys generate (local keypair) ===


keys_app = typer.Typer(
    name="keys",
    help="Local keypair management (algorithm agility).",
    no_args_is_help=True,
)
app.add_typer(keys_app, name="keys")


@keys_app.command("generate")
def keys_generate(
    algorithm: str = typer.Option(
        "ed25519",
        "--algorithm",
        help="ed25519|es256. ml-dsa-65 keygen is server-side only.",
    ),
    out: str = typer.Option(
        "",
        "--out",
        help="Path to write the private key bytes. Public key always prints to stdout.",
    ),
) -> None:
    """Generate a local keypair (offline / air-gapped flows).

    Ed25519 and ES256 emit PKCS#8 PEM. ML-DSA-65 is rejected with a
    `unsupported_algorithm` error; call `asqav agents create` to mint
    one via the cloud KMS.
    """
    from asqav import generate_local_keypair

    try:
        kp = generate_local_keypair(algorithm)  # type: ignore[arg-type]
    except (ValueError, ImportError) as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    if out:
        from asqav import _private_fs

        try:
            _private_fs.write_private_file(out, kp.private_key_pem)
        except OSError as exc:
            print(f"Error writing key file: {exc}")
            raise typer.Exit(code=1) from exc
        mode = " (mode 0600)" if _private_fs.POSIX_MODES else ""
        print(f"Private key written to {out}{mode}.")

    print("--- public key ---")
    sys.stdout.write(kp.public_key_pem.decode("utf-8", errors="replace"))


@keys_app.command("create")
def keys_create(
    name: str = typer.Argument(help="Human-readable name for the new key."),
    scope: list[str] = typer.Option(
        [],
        "--scope",
        help="Scope to grant; repeat for several (e.g. --scope agents:read --scope sign:write).",
    ),
    organization_id: str = typer.Option(
        "",
        "--organization-id",
        help="Mint the key for a specific org (owner/admin only). Defaults to the caller's org.",
    ),
) -> None:
    """Mint a new account API key; the full key is shown once.
    Calls POST `/keys` with the `ASQAV_SESSION_TOKEN` dashboard token."""
    body: dict = {"name": name, "scopes": list(scope)}
    if organization_id:
        body["organization_id"] = organization_id
    out = _session_request("POST", "/keys", body)
    if not isinstance(out, dict):
        print("Unexpected response from /keys.")
        raise typer.Exit(code=1)
    print(f"Created API key {out.get('id', '?')}: {out.get('name', name)}")
    print(f"scopes: {', '.join(out.get('scopes', []) or []) or '(none)'}")
    print(f"key:    {out.get('key', '?')}")
    print("Store this key now; it is shown only once.")


@keys_app.command("list")
def keys_list() -> None:
    """List account API keys (prefixes only, never the full secret).

    Calls GET `/keys`. Admin/owner-scoped via `ASQAV_SESSION_TOKEN`.
    """
    out = _session_request("GET", "/keys")
    rows = _rows(out)
    if not rows:
        print("No API keys found.")
        return
    for k in rows:
        revoked = k.get("revoked")
        state = "active" if revoked is False else "revoked" if revoked is True else "unknown"
        scopes = ", ".join(k.get("scopes", []) or []) or "(none)"
        print(
            f"  {k.get('id', '?')}  {k.get('name', '?')}  "
            f"prefix={k.get('key_prefix', '?')}  [{state}]  scopes={scopes}"
        )


@keys_app.command("revoke")
def keys_revoke(
    key_id: str = typer.Argument(help="API key ID to revoke. Irreversible."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Revoke an account API key.

    Calls DELETE `/keys/{key_id}`. Admin/owner-scoped via
    `ASQAV_SESSION_TOKEN`. Any client still presenting the key starts
    failing closed immediately.
    """
    if not yes:
        ok = typer.confirm(f"Revoke API key {key_id}? This cannot be undone.")
        if not ok:
            print("Cancelled.")
            raise typer.Exit()
    out = _session_request("DELETE", f"/keys/{_seg(key_id)}")
    print(f"Revoked API key {key_id}.")
    if isinstance(out, dict) and out.get("message"):
        print(out["message"])


# === replay verify (IETF chain verification) ===


# Mounted as a top-level command (not a subapp) so the existing
# `asqav replay` (session replay) keeps its current shape.
@app.command("replay-verify")
def replay_verify_cmd(
    agent_id: str = typer.Argument(help="Agent that owns the chain."),
    session_id: str = typer.Argument(help="Session whose chain to re-derive."),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Require every step to carry a cloud `signed_envelope`. Synthetic-shape fallback steps cannot prove byte-level integrity.",
    ),
    output: str = typer.Option("text", "--output", "-o", help="Output format: text or json."),
) -> None:
    """Re-derive a session's IETF chain over `sha256(canonical_json(payload))`.

    The chain hashes the payload member, not the whole envelope. Wraps
    :func:`asqav.replay`. With ``--strict`` the command fails when any step
    lacks the cloud-emitted ``signed_envelope``.
    """
    import json as json_mod

    _init_sdk()
    from asqav import APIError
    from asqav import replay as replay_api

    try:
        timeline = replay_api(agent_id, session_id)
    except APIError as exc:
        print(f"Error fetching timeline: {exc}")
        raise typer.Exit(code=1) from exc

    timeline.verify_chain()
    chain_valid = bool(timeline.compliance_chain_valid)
    synthetic_steps = [s for s in timeline.steps if s.signed_envelope is None]
    has_synthetic = bool(synthetic_steps)
    strict_pass = chain_valid and not (strict and has_synthetic)

    if output == "json":
        print(json_mod.dumps({
            "compliance_chain_valid": chain_valid,
            "strict": strict,
            "strict_pass": strict_pass,
            "step_count": len(timeline.steps),
            "synthetic_step_count": len(synthetic_steps),
            "steps": [
                {
                    "index": s.index,
                    "signature_id": getattr(s, "signature_id", None),
                    "chain_valid": getattr(s, "chain_valid", None),
                    "has_envelope": s.signed_envelope is not None,
                }
                for s in timeline.steps
            ],
        }, indent=2, default=str))
        if not strict_pass:
            raise typer.Exit(code=1)
        return

    print(f"compliance_chain_valid: {chain_valid}")
    print(f"strict: {strict}")
    print(f"steps: {len(timeline.steps)} (synthetic: {len(synthetic_steps)})")
    for s in timeline.steps:
        ok = getattr(s, "chain_valid", False)
        shape = "envelope" if s.signed_envelope is not None else "synthetic"
        marker = "ok  " if ok else "FAIL"
        print(f"  [{marker}] step {s.index} ({shape}) sig={getattr(s, 'signature_id', '?')}")
    if strict and has_synthetic:
        print("strict mode FAILED: at least one step lacks the cloud signed_envelope.")
    if not strict_pass:
        raise typer.Exit(code=1)


# === migrate run (operator commands) ===


migrate_app = typer.Typer(
    name="migrate",
    help="Operator-only DB migration runner (X-Maintenance-Key required).",
    no_args_is_help=True,
)
app.add_typer(migrate_app, name="migrate")


_SUPPORTED_MIGRATIONS = {"v3-20", "v3-21", "v3-22"}


@migrate_app.command("run")
def migrate_run(
    migration: str = typer.Argument(help="One of v3-20, v3-21, v3-22."),
) -> None:
    """Trigger a maintenance migration.

    Reads the maintenance key from the `ASQAV_MAINTENANCE_KEY` env var and
    POSTs `/maintenance/run-migration-{migration}`. Refuses to run when
    the env var is missing.
    """
    import json as json_mod
    import os

    if migration not in _SUPPORTED_MIGRATIONS:
        print(
            f"Error: unsupported migration {migration!r}. "
            f"Supported: {sorted(_SUPPORTED_MIGRATIONS)}."
        )
        raise typer.Exit(code=1)

    maintenance_key = os.environ.get("ASQAV_MAINTENANCE_KEY")
    if not maintenance_key:
        print("Error: ASQAV_MAINTENANCE_KEY env var is required for migration commands.")
        raise typer.Exit(code=1)

    # `_post` cannot inject headers, so use urllib with X-Maintenance-Key.
    from asqav import init as _init
    from asqav._http import open_no_redirect
    from asqav.client._transport import _join_url

    api_key = resolve_api_key()
    if not api_key:
        print("Error: API key required. Run `asqav login` or set ASQAV_API_KEY.")
        raise typer.Exit(code=1)

    base = resolve_api_base()
    url = _join_url(base, f"/maintenance/run-migration-{migration}")
    _require_secure(url)
    _init(api_key=api_key)

    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        url,
        method="POST",
        headers={
            "X-API-Key": api_key,
            "X-Maintenance-Key": maintenance_key,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        data=b"{}",
    )
    try:
        body = open_no_redirect(req, timeout=60).decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        print(f"HTTP {exc.code} from /maintenance/run-migration-{migration}: {detail}")
        raise typer.Exit(code=1) from exc
    except urllib.error.URLError as exc:
        print(f"Network error: {exc}")
        raise typer.Exit(code=1) from exc

    try:
        parsed = json_mod.loads(body)
        print(json_mod.dumps(parsed, indent=2))
    except json_mod.JSONDecodeError:
        print(body)


@compliance_app.command("frameworks")
def compliance_frameworks() -> None:
    # List the compliance frameworks the bundle exporter recognizes.
    from asqav.compliance import FRAMEWORKS

    for key, meta in sorted(FRAMEWORKS.items()):
        typer.echo(f"{key}\t{meta.get('name', key)}")


@compliance_app.command("export")
def compliance_export(
    session: str = typer.Option(..., "--session", help="Session ID to bundle signatures from."),
    framework: str = typer.Option(
        "eu_ai_act", "--framework", help="Compliance framework key."
    ),
    output: str = typer.Option(..., "--output", "-o", help="File to write the bundle JSON to."),
) -> None:
    """Pull a session's signatures and export a Merkle-rooted compliance bundle.

    Wraps asqav.client.get_session_signatures() + asqav.compliance.export_bundle().
    Run 'asqav compliance frameworks' to see valid framework keys.
    """
    _init_sdk()
    from asqav import APIError
    from asqav.client import get_session_signatures
    from asqav.compliance import export_bundle

    try:
        sigs = get_session_signatures(session)
    except APIError as exc:
        print(f"Error fetching signatures: {exc}")
        raise typer.Exit(code=1) from exc

    try:
        bundle = export_bundle(sigs, framework=framework)
    except ValueError as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    bundle.to_file(output)
    typer.echo(f"wrote {bundle.receipt_count} receipts to {output}")
    typer.echo(f"merkle_root: {bundle.merkle_root}")


@compliance_app.command("templates")
def compliance_templates() -> None:
    """List the report templates the cloud can generate.

    Calls GET `/compliance-reports/templates`. Use a `template_id` here as
    the `--report-type` for `asqav compliance report`.
    """
    _init_sdk()
    from asqav.client._transport import _get

    try:
        rows = _get("/compliance-reports/templates")
    except Exception as exc:
        print(f"Error listing templates: {exc}")
        raise typer.Exit(code=1) from exc
    rows = _rows(rows)
    if not rows:
        print("No report templates available.")
        return
    for t in rows:
        print(
            f"  {t.get('template_id', '?')}  framework={t.get('framework', '?')}  "
            f"{t.get('name', '')}"
        )


@compliance_app.command("report")
def compliance_report(
    report_type: str = typer.Option(
        ..., "--report-type", help="Template id (see `asqav compliance templates`)."
    ),
    name: str = typer.Option("", "--name", help="Optional report name."),
    start: str = typer.Option("", "--start", help="Window start, ISO 8601."),
    end: str = typer.Option("", "--end", help="Window end, ISO 8601."),
    agent_id: str = typer.Option("", "--agent", help="Scope the report to one agent."),
    schedule: str = typer.Option(
        "", "--schedule", help="daily|weekly|monthly to recur; omit for one-off."
    ),
) -> None:
    """Generate a compliance report. Generation runs server-side.

    Calls POST `/compliance-reports`. Returns the report metadata including
    its id and status; poll `asqav compliance reports` until status is
    `ready`, then `asqav compliance download <report_id>`.
    """
    _init_sdk()
    from asqav.client._transport import _post

    body: dict = {"report_type": report_type}
    for key, value in (
        ("name", name),
        ("start_date", start),
        ("end_date", end),
        ("agent_id", agent_id),
        ("schedule", schedule),
    ):
        if value:
            body[key] = value

    try:
        out = _post("/compliance-reports", body)
    except Exception as exc:
        print(f"Error creating report: {exc}")
        raise typer.Exit(code=1) from exc

    if not isinstance(out, dict):
        print("Unexpected response from /compliance-reports.")
        raise typer.Exit(code=1)
    print(f"Created report {out.get('id', '?')}: {out.get('name', '?')}")
    print(f"framework: {out.get('framework', '?')}")
    print(f"status:    {out.get('status', '?')}")
    print("Poll `asqav compliance reports`; download once status is ready.")


@compliance_app.command("reports")
def compliance_reports_list(
    report_status: str = typer.Option(
        "", "--status", help="Filter by status (e.g. ready, generating, failed)."
    ),
    framework: str = typer.Option("", "--framework", help="Filter by framework key."),
) -> None:
    """List generated compliance reports for the org.

    Calls GET `/compliance-reports`.
    """
    _init_sdk()
    from asqav.client._transport import _get

    path = "/compliance-reports"
    params = []
    if report_status:
        params.append(f"report_status={report_status}")
    if framework:
        params.append(f"framework={framework}")
    if params:
        path += "?" + "&".join(params)

    try:
        out = _get(path)
    except Exception as exc:
        print(f"Error listing reports: {exc}")
        raise typer.Exit(code=1) from exc

    rows = _rows(out.get("reports") if isinstance(out, dict) else None)
    if not rows:
        print("No compliance reports found.")
        return
    for r in rows:
        print(
            f"  {r.get('id', '?')}  {r.get('name', '?')}  "
            f"framework={r.get('framework', '?')}  status={r.get('status', '?')}  "
            f"records={r.get('record_count', '?')}"
        )


@compliance_app.command("download")
def compliance_download(
    report_id: str = typer.Argument(help="Report ID to download."),
    output_file: str = typer.Option(
        ..., "--output-file", "-o", help="Path to write the report PDF."
    ),
) -> None:
    """Download a ready compliance report PDF.

    Calls GET `/compliance-reports/{report_id}/download`, which streams a
    PDF (not JSON). The cloud returns 409 when the report is not yet
    `ready`, so generate first and poll `asqav compliance reports`.
    """
    import urllib.error
    import urllib.request

    _init_sdk()
    from asqav import client as _client_mod
    from asqav._http import open_no_redirect

    url = _client_mod._transport._join_url(
        _client_mod._transport._api_base,
        f"/compliance-reports/{_seg(report_id)}/download",
    )
    _require_secure(url)
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"X-API-Key": _client_mod._transport._api_key or "", "User-Agent": USER_AGENT},
    )
    try:
        data = open_no_redirect(req, timeout=60)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        print(f"HTTP {exc.code} downloading report: {detail}")
        raise typer.Exit(code=1) from exc
    except urllib.error.URLError as exc:
        print(f"Network error: {exc}")
        raise typer.Exit(code=1) from exc

    try:
        with open(output_file, "wb") as f:
            f.write(data)
    except OSError as exc:
        print(f"Error writing report: {exc}")
        raise typer.Exit(code=1) from exc
    print(f"wrote {len(data)} bytes to {output_file}")


# === observability (read metrics) ===


observability_app = typer.Typer(
    name="observability",
    help="Read observability metrics (24h summary + per-window detail).",
    no_args_is_help=True,
)
app.add_typer(observability_app, name="observability")


@observability_app.command("summary")
def observability_summary(
    output: str = typer.Option(
        "text", "--output", "-o", help="Output format: text or json."
    ),
) -> None:
    """Show the 24h observability summary (all tiers).

    Calls GET `/observability/summary`: total actions, active agents,
    tokens, cost, and weighted-average latency over the last 24 hours.
    """
    import json as json_mod

    _init_sdk()
    from asqav.client._transport import _get

    try:
        data = _get("/observability/summary")
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    if output == "json":
        print(json_mod.dumps(data, indent=2, default=str))
        return
    print(f"total_actions:      {data.get('total_actions', '?')}")
    print(f"agents_active:      {data.get('total_agents_active', '?')}")
    print(f"total_tokens:       {data.get('total_tokens', '?')}")
    print(f"total_cost_usd:     {data.get('total_cost_usd', '?')}")
    latency = data.get("avg_latency_ms")
    print(f"avg_latency_ms:     {latency if latency is not None else 'n/a'}")


@observability_app.command("metrics")
def observability_metrics(
    hours: int = typer.Option(24, "--hours", help="Lookback window in hours."),
    window: str = typer.Option(
        "1hr", "--window", help="Window granularity (e.g. 1hr, 1day)."
    ),
    output: str = typer.Option(
        "text", "--output", "-o", help="Output format: text or json."
    ),
) -> None:
    """Show per-window metric rows (requires the full observability feature).

    Calls GET `/observability/metrics`.
    """
    import json as json_mod

    _init_sdk()
    from asqav.client._transport import _get

    path = f"/observability/metrics?hours={hours}&window_type={window}"
    try:
        data = _get(path)
    except Exception as exc:
        print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc

    if output == "json":
        print(json_mod.dumps(data, indent=2, default=str))
        return
    rows = _rows(data.get("metrics") if isinstance(data, dict) else None)
    if not rows:
        print("No metrics in the window.")
        return
    for m in rows:
        lat = m.get("latency", {}) or {}
        print(
            f"  {m.get('window_start', '?')}  agent={m.get('agent_id', '?')}  "
            f"actions={m.get('total_actions', '?')}  "
            f"failed={m.get('failed_actions', '?')}  "
            f"p95={lat.get('p95_ms', 'n/a')}ms"
        )



# Lets `python -m asqav.cli ...` dispatch the same app as the console script.
if __name__ == "__main__":
    app()
