"""agent-receipts adapter: W3C-VC AgentReceipt, Ed25519 over
strict RFC 8785 JCS. Keys: did:key or injected map, never a live fetch."""
from __future__ import annotations

import base64
from typing import Any

from ..adapter import ChainStep, FormatAdapter, SignatureMaterial
from ..canonical import jcs_rfc8785
from ..core import sha256_hex
from ..did import resolve_ed25519_key

#: SHA-256 hash prefix the chain field carries before the hex digest.
_SHA256_PREFIX = "sha256:"


    # The receipt minus ``proof`` - the exact object the signature covers.
def _signable(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k != "proof"}


    # Decode a multibase ``u`` (base64url, no padding) proofValue to raw bytes.
def _multibase_u_decode(value: str) -> bytes:
    if not value or value[0] != "u":
        raise ValueError("proofValue is not multibase 'u' (base64url) encoded")
    body = value[1:]
    return base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))


def _chain(doc: dict) -> dict:
    sub = doc.get("credentialSubject")
    chain = sub.get("chain") if isinstance(sub, dict) else None
    return chain if isinstance(chain, dict) else {}


    # agent-receipts: chain is "sha256:" + hex JCS(predecessor without proof).
    # Genesis carries the field null, unlike the AERF omit-on-genesis rule.
class AgentReceiptsAdapter(FormatAdapter):

    name = "agentreceipts"

    def detect(self, doc: dict) -> bool:
        types = doc.get("type")
        proof = doc.get("proof")
        if not isinstance(types, list) or "AgentReceipt" not in types:
            return False
        return isinstance(proof, dict) and isinstance(proof.get("proofValue"), str)

    def extract_signature(self, doc: dict) -> SignatureMaterial:
        proof = doc.get("proof", {})
        try:
            sig = _multibase_u_decode(proof.get("proofValue", ""))
        except (ValueError, base64.binascii.Error):
            sig = b""
        return SignatureMaterial(sig=sig, alg="Ed25519", kid=proof.get("verificationMethod", ""))

    def resolve_key(self, doc: dict, key_provider: Any) -> tuple[bytes | None, str]:
        kid = doc.get("proof", {}).get("verificationMethod", "")
        return resolve_ed25519_key(kid, key_provider)

    def unsigned_members(self, doc: dict) -> list[str]:
        checked = ("type", "verificationMethod", "proofValue")
        return [f"proof.{k}" for k in doc["proof"] if k not in checked]

    def signing_input(self, doc: dict) -> bytes:
        # Strict-JCS bytes of the receipt minus proof, signed with no pre-hash.
        return jcs_rfc8785(_signable(doc))

    def chain_step(self, doc: dict) -> ChainStep:
        chain = _chain(doc)
        present = "previous_receipt_hash" in chain
        prev = chain.get("previous_receipt_hash")
        is_genesis = present and prev is None
        return ChainStep(
            prev_field=prev,
            is_genesis=is_genesis,
            recompute=lambda pred: _SHA256_PREFIX + sha256_hex(jcs_rfc8785(_signable(pred))),
        )

    def schema(self, doc: dict) -> tuple[str, str]:
        """Structural check; the verificationMethod DID must equal issuer.id,
        stricter than spec, fail-closed until DID-document resolution."""
        required = (
            "@context",
            "id",
            "type",
            "version",
            "issuer",
            "issuanceDate",
            "credentialSubject",
            "proof",
        )
        missing = [f for f in required if f not in doc]
        if missing:
            return "FAIL", f"missing required VC fields: {','.join(missing)}"
        types = doc.get("type")
        if not isinstance(types, list) or "VerifiableCredential" not in types or "AgentReceipt" not in types:
            return "FAIL", "type must include VerifiableCredential and AgentReceipt"
        if doc.get("proof", {}).get("type") != "Ed25519Signature2020":
            return "FAIL", "proof.type must be Ed25519Signature2020"
        issuer = doc.get("issuer")
        issuer_did = issuer.get("id") if isinstance(issuer, dict) else issuer
        method = doc["proof"].get("verificationMethod")
        vm_did = method.split("#")[0] if isinstance(method, str) else ""
        if not vm_did or vm_did != issuer_did:
            # in-receipt did:key must bind to issuer, never the signer
            return "FAIL", "proof.verificationMethod is not controlled by issuer (signing-key DID != issuer DID)"
        chain = _chain(doc)
        if "previous_receipt_hash" not in chain:
            return "FAIL", "chain.previous_receipt_hash must be present (null on genesis), never omitted"
        return "PASS", "required VC fields present; type AgentReceipt; chain link well-formed"
