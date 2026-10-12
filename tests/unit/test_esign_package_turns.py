"""Tests for src/services/esign_package_turns.py."""

from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignSigner,
    EsignSignerStatus,
)

from src.services.esign_package_turns import (
    recipient_documents,
    recipient_for_token,
    recipients_now_due,
    waiting_recipients,
)


def _package(signers_per_doc: list[list[tuple[str, int]]]):
    """In-memory package; each doc lists its (email, order) signers."""
    package = EsignPackage(
        client_id=1,
        name="Pkg",
        entity_type="driver",
        entity_id=1,
        signer_name="First",
        signer_email=signers_per_doc[0][0][0],
    )
    agreements = []
    for idx, doc_signers in enumerate(signers_per_doc):
        agreement = EsignAgreement(
            client_id=1,
            template_id=1,
            entity_type="driver",
            entity_id=1,
            package_order=idx + 1,
        )
        agreement.signers = [
            EsignSigner(name=email.split("@")[0], email=email, order=order)
            for email, order in doc_signers
        ]
        agreements.append(agreement)
    return package, agreements


class TestSameEmailAtTwoOrders:
    """One address signing twice (common when a sender tests on themselves)."""

    def test_each_link_opens_its_own_order(self):
        package, agreements = _package(
            [[("me@x.com", 1), ("me@x.com", 2)], [("me@x.com", 1), ("me@x.com", 2)]]
        )

        first = recipient_for_token(package, agreements, package.signer_token)
        second_token = agreements[0].signers[1].token
        second = recipient_for_token(package, agreements, second_token)

        assert first is not None and first.order == 1
        assert second is not None and second.order == 2
        assert [s.order for _, s in recipient_documents(agreements, second)] == [2, 2]

    def test_turn_moves_to_the_second_order_when_the_first_is_done(self):
        package, agreements = _package(
            [[("me@x.com", 1), ("me@x.com", 2)], [("me@x.com", 1), ("me@x.com", 2)]]
        )
        for agreement in agreements:
            agreement.signers[0].status = EsignSignerStatus.signed

        due = recipients_now_due(package, agreements, agreements[1].signers[0])

        assert [r.order for r in due] == [2]
        assert due[0].token == agreements[0].signers[1].token


class TestTurns:
    def test_nobody_is_due_while_the_signer_has_documents_left(self):
        package, agreements = _package(
            [[("a@x.com", 1), ("b@x.com", 2)], [("a@x.com", 1), ("b@x.com", 2)]]
        )
        agreements[0].signers[0].status = EsignSignerStatus.signed

        assert recipients_now_due(package, agreements, agreements[0].signers[0]) == []
        assert [r.email for r in waiting_recipients(package, agreements)] == ["a@x.com"]

    def test_a_token_outside_the_package_resolves_to_nobody(self):
        package, agreements = _package([[("a@x.com", 1)]])
        _, other = _package([[("a@x.com", 1)]])

        assert (
            recipient_for_token(package, agreements, other[0].signers[0].token) is None
        )
