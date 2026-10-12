"""Whose turn a multi-recipient e-sign package is on, and the link that reaches them.

A package's documents are created from one recipient list, so a recipient is
the same ``(order, email)`` on every document. Each recipient gets one package
link, ``/sign/package/{package.uuid}/{token}``:

- the first recipient's token is the package's own ``signer_token`` — the link
  every package has always been sent with, so links already in inboxes keep
  working;
- anyone after them is linked by their own signer token from the first
  document they appear on. That token already lets them sign that document,
  so the package link grants nothing it did not.

Sequential packages move one recipient at a time: the next recipient is emailed
their package link once the one before has signed every document, rather than
once per document as each is signed.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from uuid import UUID

from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignPackage,
    EsignSigner,
    EsignSignerStatus,
)


@dataclass(frozen=True)
class PackageRecipient:
    order: int
    email: str
    name: str
    token: UUID  # the token their package link carries

    def matches(self, signer: EsignSigner) -> bool:
        return signer.order == self.order and _same_email(signer.email, self.email)


def _same_email(a: str | None, b: str | None) -> bool:
    return (a or "").strip().lower() == (b or "").strip().lower()


def _by_package_order(agreements: Iterable[EsignAgreement]) -> list[EsignAgreement]:
    return sorted(agreements, key=lambda a: a.package_order or 0)


def package_recipients(
    package: EsignPackage, agreements: Iterable[EsignAgreement]
) -> list[PackageRecipient]:
    """Every distinct recipient across the package, in signing order."""
    seen: dict[tuple[int, str], EsignSigner] = {}
    for agreement in _by_package_order(agreements):
        for signer in sorted(agreement.signers or [], key=lambda s: s.order):
            key = (signer.order, (signer.email or "").strip().lower())
            seen.setdefault(key, signer)

    ordered = sorted(seen.values(), key=lambda s: s.order)
    # The package's own token belongs to the recipient it was created for.
    primary = next(
        (s for s in ordered if _same_email(s.email, package.signer_email)),
        ordered[0] if ordered else None,
    )
    return [
        PackageRecipient(
            order=s.order,
            email=s.email,
            name=s.name,
            token=package.signer_token if s is primary else s.token,
        )
        for s in ordered
    ]


def recipient_for_token(
    package: EsignPackage, agreements: Iterable[EsignAgreement], token: UUID
) -> PackageRecipient | None:
    """The recipient a package link's token identifies, or ``None``."""
    agreements = list(agreements)
    recipients = package_recipients(package, agreements)
    if token == package.signer_token:
        return next((r for r in recipients if r.token == token), None)
    for agreement in agreements:
        for signer in agreement.signers or []:
            if signer.token == token:
                return next((r for r in recipients if r.matches(signer)), None)
    return None


def recipient_documents(
    agreements: Iterable[EsignAgreement], recipient: PackageRecipient
) -> list[tuple[EsignAgreement, EsignSigner]]:
    """Each document the recipient signs, with their signer row, in package order."""
    pairs: list[tuple[EsignAgreement, EsignSigner]] = []
    for agreement in _by_package_order(agreements):
        signer = next(
            (s for s in agreement.signers or [] if recipient.matches(s)), None
        )
        if signer is not None:
            pairs.append((agreement, signer))
    return pairs


def _has_unsigned(
    agreements: Sequence[EsignAgreement], recipient: PackageRecipient
) -> bool:
    return any(
        agreement.status != EsignAgreementStatus.voided
        and signer.status != EsignSignerStatus.signed
        for agreement, signer in recipient_documents(agreements, recipient)
    )


def waiting_recipients(
    package: EsignPackage, agreements: Iterable[EsignAgreement]
) -> list[PackageRecipient]:
    """Who a sequential package is waiting on: the lowest order with unsigned work.

    Usually one recipient; more only when several share an order, which
    sequential signing treats as signing together.
    """
    agreements = list(agreements)
    pending = [
        r
        for r in package_recipients(package, agreements)
        if _has_unsigned(agreements, r)
    ]
    if not pending:
        return []
    turn = min(r.order for r in pending)
    return [r for r in pending if r.order == turn]


def recipients_now_due(
    package: EsignPackage,
    agreements: Iterable[EsignAgreement],
    signed_by: EsignSigner,
) -> list[PackageRecipient]:
    """Recipients whose turn starts because *signed_by* just signed.

    Empty while *signed_by*'s recipient still has documents to sign, and when
    the turn did not move past them (a co-signer at the same order is still
    going, or nobody is left).
    """
    agreements = list(agreements)
    waiting = waiting_recipients(package, agreements)
    if not waiting or waiting[0].order <= signed_by.order:
        return []
    return waiting


def package_signing_url(
    frontend_base_url: str, package: EsignPackage, recipient: PackageRecipient
) -> str:
    base = frontend_base_url.rstrip("/")
    return f"{base}/sign/package/{package.uuid}/{recipient.token}"
