"""Where PEV files are filed (ENG-774)."""

import pytest
from fleetmule_core.models.document import EntityType
from fleetmule_core.models.driver import Driver, LifecycleStage

from src.services.pev_documents import (
    PEV_DOC_TYPE,
    pev_document_entity_type,
    pev_document_type,
)


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        (LifecycleStage.lead, EntityType.candidate),
        (LifecycleStage.screening, EntityType.candidate),
        (LifecycleStage.background_check, EntityType.candidate),
        (LifecycleStage.offer, EntityType.candidate),
        (LifecycleStage.onboarding, EntityType.candidate),
        (LifecycleStage.active, EntityType.driver),
        (LifecycleStage.inactive, EntityType.driver),
        (LifecycleStage.terminated, EntityType.driver),
    ],
)
def test_entity_type_follows_the_profile_the_record_is_on(stage, expected):
    driver = Driver(client_id=1, first_name="A", last_name="B", lifecycle_stage=stage)

    assert pev_document_entity_type(driver) == expected


def test_default_list_resolves_to_the_platform_slot():
    assert pev_document_type(None, EntityType.candidate) == PEV_DOC_TYPE
    assert pev_document_type({}, EntityType.driver) == PEV_DOC_TYPE


def test_carrier_spelling_of_the_slot_wins():
    settings = {"required_documents": {"candidate": ["PRE-EMPLOYMENT  Verification"]}}

    assert (
        pev_document_type(settings, EntityType.candidate)
        == "PRE-EMPLOYMENT  Verification"
    )


def test_previous_employment_verification_names_the_same_slot():
    settings = {
        "required_documents": {
            "driver": ["CDL Front", "Previous Employment Verification"]
        }
    }

    assert (
        pev_document_type(settings, EntityType.driver)
        == "Previous Employment Verification"
    )


def test_the_platform_spelling_is_preferred_when_a_list_carries_both():
    settings = {
        "required_documents": {
            "candidate": ["Previous employment verification", PEV_DOC_TYPE]
        }
    }

    assert pev_document_type(settings, EntityType.candidate) == PEV_DOC_TYPE


def test_a_list_without_the_slot_falls_back_to_the_platform_slot():
    settings = {"required_documents": {"candidate": ["CDL Front", "Medical card"]}}

    assert pev_document_type(settings, EntityType.candidate) == PEV_DOC_TYPE


def test_the_list_read_is_the_entity_types_own():
    settings = {
        "required_documents": {
            "candidate": ["Previous employment verification"],
            "driver": ["CDL Front"],
        }
    }

    assert (
        pev_document_type(settings, EntityType.candidate)
        == "Previous employment verification"
    )
    assert pev_document_type(settings, EntityType.driver) == PEV_DOC_TYPE
