"""Operation briefs and parameter descriptions in the agent tool manifest (CA-01, CA-02).

Three layers, kept apart on purpose:

* the generator's mechanics, against synthetic OpenAPI documents, so each rule is
  proved without depending on what any real route happens to declare;
* enforcement: every agent-tagged operation has a brief and every agent-facing
  parameter a description, on the live app and on the committed manifest, with
  both generator switches on. A gap fails with the operations named, so the PR
  that adds an undescribed route sees what to write;
* the committed manifest, for the routes a model confuses or can hurt somebody
  with (writes that message someone, cost money, or delete), and the content
  rules the briefs follow (who is messaged, what is paid, whose setting).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from src.api import agent_action as declarations

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "generate_agent_tool_manifest.py"
_MANIFEST = _ROOT / "artifacts" / "agent_tool_manifest.json"


@pytest.fixture(scope="module")
def generator() -> Any:
    spec = importlib.util.spec_from_file_location("_manifest_gen_briefs", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["_manifest_gen_briefs"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    return json.loads(_MANIFEST.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tools(committed) -> dict[str, dict[str, Any]]:
    return {t["operation_id"]: t for t in committed["tools"]}


def _doc(
    operation_id: str = "do_thing",
    *,
    method: str = "post",
    extra: dict[str, Any] | None = None,
    parameters: list[dict[str, Any]] | None = None,
    body: dict[str, Any] | None = None,
    domains: tuple[str, ...] = ("agent:tasks",),
) -> dict[str, Any]:
    """One agent-tagged operation, with whatever the test needs on it."""
    operation: dict[str, Any] = {
        "tags": ["tasks", *domains],
        "description": "Do a thing.",
        "operationId": operation_id,
        "parameters": parameters or [],
        "x-agent-action": "other",
        **(extra or {}),
    }
    if body is not None:
        operation["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": body}},
        }
    return {"components": {}, "paths": {"/api/v1/thing": {method: operation}}}


def _entry(manifest: dict[str, Any]) -> dict[str, Any]:
    (entry,) = manifest["tools"]
    return entry


# ---------------------------------------------------------------------------
# The declaration helpers
# ---------------------------------------------------------------------------


class TestDeclaringAnOperationsSurface:
    def test_the_generator_spells_the_extension_keys_the_routes_write(self, generator):
        assert generator.AGENT_ACTION_KEY == declarations.AGENT_ACTION_KEY
        assert generator.AGENT_BRIEF_KEY == declarations.AGENT_BRIEF_KEY
        assert generator.AGENT_PARAMS_KEY == declarations.AGENT_PARAMS_KEY
        assert generator.AGENT_SERVER_OWNED_KEY == declarations.AGENT_SERVER_OWNED_KEY
        assert generator.BRIEF_MAX_CHARS == declarations.BRIEF_MAX_CHARS

    def test_a_bare_action_is_what_it_always_was(self):
        assert declarations.agent_action("order_mvr") == {"x-agent-action": "order_mvr"}

    def test_a_write_declares_its_action_and_its_brief_together(self):
        extra = declarations.agent_action("other", brief="  Archives   a unit.  ")

        assert extra == {"x-agent-action": "other", "x-agent-brief": "Archives a unit."}

    def test_a_read_declares_a_brief_and_no_action(self):
        extra = declarations.agent_brief("Lists open alerts.")

        assert extra == {"x-agent-brief": "Lists open alerts."}
        assert declarations.declared_action(extra) is None
        assert declarations.declared_brief(extra) == "Lists open alerts."

    def test_parameter_descriptions_and_server_owned_fields_are_carried(self):
        extra = declarations.agent_action(
            "update_driver",
            params={"notes": "Free text."},
            server_owned={
                "contract_status": "Follows the e-sign contract.",
                "status": {"values": ["terminated"], "reason": "Use terminate_driver."},
            },
        )

        assert declarations.declared_params(extra) == {"notes": "Free text."}
        assert declarations.declared_server_owned(extra) == {
            "contract_status": {"reason": "Follows the e-sign contract."},
            "status": {"reason": "Use terminate_driver.", "values": ["terminated"]},
        }

    def test_nothing_declared_reads_back_empty(self):
        assert declarations.declared_brief(None) is None
        assert declarations.declared_params(None) == {}
        assert declarations.declared_server_owned({}) == {}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"brief": ""},
            {"brief": "   "},
            {"params": {"notes": ""}},
            {"params": {"": "text"}},
            {"server_owned": {"status": ""}},
            {"server_owned": {"status": {"values": ["x"]}}},
            {"server_owned": {"status": {"reason": "r", "values": []}}},
            {"server_owned": {"status": {"reason": "r", "values": [1]}}},
        ],
    )
    def test_a_malformed_declaration_fails_when_the_route_module_loads(self, kwargs):
        with pytest.raises(ValueError):
            declarations.agent_action("other", **kwargs)

    def test_an_overlong_brief_is_not_refused_at_import(self):
        """Length is the generator's check, so a domain can be finished in pieces."""
        long = "x" * (declarations.BRIEF_MAX_CHARS + 1)

        assert declarations.declared_brief(declarations.agent_brief(long)) == long


# ---------------------------------------------------------------------------
# The brief reaches the manifest
# ---------------------------------------------------------------------------


class TestBriefsReachTheManifest:
    def test_a_declared_brief_is_copied_into_its_entry(self, generator):
        manifest, unusable = generator.build_manifest(
            _doc(extra={"x-agent-brief": "Does a thing."})
        )

        assert unusable == []
        assert _entry(manifest)["brief"] == "Does a thing."

    def test_an_operation_without_one_carries_no_key(self, generator):
        manifest, _ = generator.build_manifest(_doc())

        assert "brief" not in _entry(manifest)

    def test_a_read_carries_its_brief_too(self, generator):
        doc = _doc(method="get", extra={"x-agent-brief": "Reads a thing."})
        del doc["paths"]["/api/v1/thing"]["get"]["x-agent-action"]

        manifest, unusable = generator.build_manifest(doc)

        assert unusable == []
        assert _entry(manifest)["brief"] == "Reads a thing."

    def test_the_declaration_itself_never_reaches_the_entry(self, generator):
        manifest, _ = generator.build_manifest(
            _doc(
                extra={
                    "x-agent-brief": "Does a thing.",
                    "x-agent-params": {"limit": "How many."},
                    "x-agent-server-owned": {"x": {"reason": "r"}},
                },
                parameters=[
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}}
                ],
                body={"type": "object", "properties": {"x": {"type": "string"}}},
            )
        )

        assert not any(key.startswith("x-agent") for key in _entry(manifest))


# ---------------------------------------------------------------------------
# What counts as a brief
# ---------------------------------------------------------------------------


def _manifest_of(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"tools": list(entries)}


def _tool(operation_id: str, brief: str | None, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "operation_id": operation_id,
        "agent_domains": ["tasks"],
        "parameters_json_schema": {"type": "object", "properties": {}},
        **extra,
    }
    if brief is not None:
        entry["brief"] = brief
    return entry


class TestBriefProblems:
    def test_a_missing_brief_is_named(self, generator):
        problems = generator.brief_problems(_manifest_of(_tool("a_b", None)))

        assert problems == {"a_b": "no brief"}

    def test_a_brief_at_the_limit_passes_and_one_over_does_not(self, generator):
        limit = generator.BRIEF_MAX_CHARS

        problems = generator.brief_problems(
            _manifest_of(
                _tool("ok_one", "x" * limit), _tool("too_long", "x" * (limit + 1))
            )
        )

        assert list(problems) == ["too_long"]
        assert str(limit + 1) in problems["too_long"]

    def test_a_brief_that_only_restates_the_name_is_not_a_brief(self, generator):
        """``Create lawyer`` for ``create_lawyer`` is the summary's failure, repeated."""
        problems = generator.brief_problems(
            _manifest_of(
                _tool("create_lawyer", "Create lawyer."),
                _tool("create_claim", "Opens a claim on an incident."),
            )
        )

        assert list(problems) == ["create_lawyer"]

    def test_a_real_brief_passes(self, generator):
        assert (
            generator.brief_problems(_manifest_of(_tool("a_b", "Does X, not Y."))) == {}
        )


# ---------------------------------------------------------------------------
# What counts as a described parameter
# ---------------------------------------------------------------------------


def _with_properties(**properties: dict[str, Any]) -> dict[str, Any]:
    return _tool(
        "op_one",
        "A brief.",
        parameters_json_schema={"type": "object", "properties": properties},
    )


class TestUndescribedParameters:
    def test_a_title_is_not_a_description(self, generator):
        gaps = generator.undescribed_parameters(
            _manifest_of(_with_properties(license_expiry={"title": "License Expiry"}))
        )

        assert gaps == {"op_one": ["license_expiry"]}

    def test_client_id_and_env_are_never_asked_for(self, generator):
        gaps = generator.undescribed_parameters(
            _manifest_of(
                _with_properties(
                    client_id={"type": "integer"},
                    env={"type": "string"},
                    notes={"description": "Free text."},
                )
            )
        )

        assert gaps == {}

    def test_a_blank_description_does_not_count(self, generator):
        gaps = generator.undescribed_parameters(
            _manifest_of(_with_properties(notes={"description": "   "}))
        )

        assert gaps == {"op_one": ["notes"]}

    def test_gaps_are_listed_in_a_stable_order(self, generator):
        gaps = generator.undescribed_parameters(
            _manifest_of(_with_properties(b={}, a={}))
        )

        assert gaps == {"op_one": ["a", "b"]}


class TestCoverageReport:
    def test_counts_are_per_domain_and_overall(self, generator):
        manifest = _manifest_of(
            _tool(
                "one_op",
                "Does one.",
                agent_domains=["hiring", "driver_ops"],
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "client_id": {},
                        "a": {"description": "x"},
                        "b": {},
                    },
                },
            ),
            _tool("two_op", None, agent_domains=["hiring"]),
        )

        rows = generator.coverage(manifest)

        assert rows["ALL"]["ops"] == 2
        assert rows["ALL"]["ops_with_brief"] == 1
        assert rows["ALL"]["ops_without_brief"] == 1
        assert rows["hiring"]["ops"] == 2
        assert rows["driver_ops"]["ops"] == 1
        assert rows["driver_ops"]["params"] == 2
        assert rows["driver_ops"]["params_with_description"] == 1
        assert rows["driver_ops"]["params_without_description"] == 1

    def test_the_table_names_every_domain(self, generator):
        rows = generator.coverage(
            _manifest_of(_tool("a_b", "x", agent_domains=["fleet"]))
        )

        text = generator.format_coverage(rows)

        assert "fleet" in text and "ALL" in text


class TestEnforcement:
    """Report mode lists nothing as a failure; a flipped switch does."""

    def _gappy(self) -> dict[str, Any]:
        return _manifest_of(
            _tool(
                "a_b",
                None,
                parameters_json_schema={"type": "object", "properties": {"x": {}}},
            )
        )

    def test_nothing_fails_while_both_checks_are_in_report_mode(self, generator):
        assert (
            generator.enforcement_failures(self._gappy(), briefs=False, params=False)
            == []
        )

    def test_a_missing_brief_fails_once_briefs_are_enforced(self, generator):
        failures = generator.enforcement_failures(
            self._gappy(), briefs=True, params=False
        )

        assert failures == ["a_b: no brief"]

    def test_an_undescribed_parameter_fails_once_descriptions_are_enforced(
        self, generator
    ):
        failures = generator.enforcement_failures(
            self._gappy(), briefs=False, params=True
        )

        assert len(failures) == 1 and "x" in failures[0]

    def test_a_clean_manifest_passes_both(self, generator):
        clean = _manifest_of(
            _tool(
                "a_b",
                "Does a thing.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"x": {"description": "d"}},
                },
            )
        )

        assert generator.enforcement_failures(clean, briefs=True, params=True) == []


# ---------------------------------------------------------------------------
# Descriptions the generator used to lose
# ---------------------------------------------------------------------------


class TestDescriptionsSurviveTheMerge:
    def test_a_query_parameters_own_description_reaches_its_schema(self, generator):
        """It sits on the OpenAPI parameter object, beside a schema that has only a title."""
        manifest, _ = generator.build_manifest(
            _doc(
                method="get",
                parameters=[
                    {
                        "name": "sort_by",
                        "in": "query",
                        "description": "Column to sort by.",
                        "schema": {"type": "string", "title": "Sort By"},
                    }
                ],
            )
        )

        prop = _entry(manifest)["parameters_json_schema"]["properties"]["sort_by"]
        assert prop["description"] == "Column to sort by."
        assert prop["x-param-in"] == "query"

    def test_a_body_fields_description_is_kept(self, generator):
        manifest, _ = generator.build_manifest(
            _doc(
                body={
                    "type": "object",
                    "properties": {"n": {"type": "string", "description": "A note."}},
                }
            )
        )

        assert (
            _entry(manifest)["parameters_json_schema"]["properties"]["n"]["description"]
            == "A note."
        )


class TestARouteCanDescribeItsOwnParameters:
    def test_params_supplies_a_description_the_schema_lacks(self, generator):
        manifest, unusable = generator.build_manifest(
            _doc(
                extra={
                    "x-agent-params": {
                        "license_expiry": "The CDL's expiry, not the medical's."
                    }
                },
                body={
                    "type": "object",
                    "properties": {"license_expiry": {"type": "string"}},
                },
            )
        )

        assert unusable == []
        prop = _entry(manifest)["parameters_json_schema"]["properties"][
            "license_expiry"
        ]
        assert prop["description"] == "The CDL's expiry, not the medical's."

    def test_it_reaches_a_path_parameter_too(self, generator):
        doc = _doc(
            extra={"x-agent-params": {"thing_id": "Id of the thing."}},
            parameters=[
                {
                    "name": "thing_id",
                    "in": "path",
                    "required": True,
                    "schema": {"type": "integer"},
                }
            ],
        )
        doc["paths"] = {"/api/v1/thing/{thing_id}": doc["paths"]["/api/v1/thing"]}

        manifest, unusable = generator.build_manifest(doc)

        assert unusable == []
        prop = _entry(manifest)["parameters_json_schema"]["properties"]["thing_id"]
        assert prop["description"] == "Id of the thing."
        assert prop["x-param-in"] == "path"

    def test_a_field_inside_an_optional_body_is_found(self, generator):
        manifest, unusable = generator.build_manifest(
            _doc(
                extra={"x-agent-params": {"send_email": "Email the link."}},
                body={
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"send_email": {"type": "boolean"}},
                        },
                        {"type": "null"},
                    ]
                },
            )
        )

        assert unusable == []
        body = _entry(manifest)["parameters_json_schema"]["properties"]["body"]
        assert (
            body["anyOf"][0]["properties"]["send_email"]["description"]
            == "Email the link."
        )

    def test_describing_a_field_the_operation_lacks_fails_the_run(self, generator):
        """A typo would otherwise ship as a description nobody ever sees."""
        manifest, unusable = generator.build_manifest(
            _doc(extra={"x-agent-params": {"lisence_expiry": "typo"}})
        )

        assert manifest["tools"] == []
        assert len(unusable) == 1 and "lisence_expiry" in unusable[0]


# ---------------------------------------------------------------------------
# Server-owned fields leave the schema
# ---------------------------------------------------------------------------

_PERSON = {
    "type": "object",
    "required": ["first_name"],
    "properties": {
        "first_name": {"type": "string"},
        "contract_status": {"type": "string", "enum": ["pending", "signed"]},
        "status": {
            "anyOf": [
                {
                    "type": "string",
                    "enum": ["lead", "active", "terminated", "archived"],
                },
                {"type": "null"},
            ],
            "default": "lead",
        },
    },
}


class TestServerOwnedFieldsAreNotOffered:
    def _build(self, generator, owned, body=None):
        return generator.build_manifest(
            _doc(extra={"x-agent-server-owned": owned}, body=body or _PERSON)
        )

    def test_a_forbidden_field_is_removed_from_the_schema(self, generator):
        manifest, unusable = self._build(
            generator, {"contract_status": {"reason": "r"}}
        )

        assert unusable == []
        properties = _entry(manifest)["parameters_json_schema"]["properties"]
        assert "contract_status" not in properties
        assert "first_name" in properties

    def test_forbidden_values_leave_the_enum_and_the_description_says_why(
        self, generator
    ):
        manifest, unusable = self._build(
            generator,
            {
                "status": {
                    "values": ["terminated", "archived"],
                    "reason": "Use terminate_driver.",
                }
            },
        )

        assert unusable == []
        status = _entry(manifest)["parameters_json_schema"]["properties"]["status"]
        assert status["anyOf"][0]["enum"] == ["lead", "active"]
        assert "terminated, archived" in status["description"]
        assert "Use terminate_driver." in status["description"]

    def test_values_are_matched_without_regard_to_case(self, generator):
        manifest, _ = self._build(
            generator, {"status": {"values": ["TERMINATED"], "reason": "r"}}
        )

        status = _entry(manifest)["parameters_json_schema"]["properties"]["status"]
        assert "terminated" not in status["anyOf"][0]["enum"]

    def test_a_default_that_is_forbidden_is_dropped_with_it(self, generator):
        manifest, _ = self._build(
            generator, {"status": {"values": ["lead"], "reason": "r"}}
        )

        assert (
            "default"
            not in _entry(manifest)["parameters_json_schema"]["properties"]["status"]
        )

    def test_a_field_inside_an_optional_body_is_removed_where_it_lives(self, generator):
        body = {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "send_email": {"type": "boolean"},
                        "send_sms": {"type": "boolean"},
                    },
                },
                {"type": "null"},
            ]
        }

        manifest, unusable = self._build(generator, {"send_sms": {"reason": "r"}}, body)

        assert unusable == []
        branch = _entry(manifest)["parameters_json_schema"]["properties"]["body"][
            "anyOf"
        ][0]
        assert list(branch["properties"]) == ["send_email"]

    def test_a_required_field_cannot_be_forbidden(self, generator):
        manifest, unusable = self._build(generator, {"first_name": {"reason": "r"}})

        assert manifest["tools"] == []
        assert len(unusable) == 1 and "requires" in unusable[0]

    def test_a_field_the_operation_does_not_take_fails_the_run(self, generator):
        manifest, unusable = self._build(generator, {"hired_dte": {"reason": "r"}})

        assert manifest["tools"] == []
        assert len(unusable) == 1 and "hired_dte" in unusable[0]

    def test_restricting_values_of_a_field_that_is_not_an_enum_fails_the_run(
        self, generator
    ):
        manifest, unusable = self._build(
            generator, {"first_name": {"values": ["x"], "reason": "r"}}
        )

        assert manifest["tools"] == []
        assert unusable


# ---------------------------------------------------------------------------
# The committed manifest: the routes done first
# ---------------------------------------------------------------------------

#: The confusable and high-risk set CA-01/CA-02 wrote first (now every operation
#: is covered; this list pins that these particular ones exist as tools).
FIRST_PASS_OPERATIONS = frozenset(
    {
        # archive / terminate / restore
        "archive_candidate", "archive_driver", "archive_vehicle",
        "archive_esign_agreement", "archive_esign_package",
        "archive_esign_template_package", "terminate_driver",
        "restore_candidate", "restore_driver", "restore_vehicle",
        "restore_esign_agreement", "restore_esign_package",
        "void_esign_agreement", "void_esign_package",
        # people and vehicles
        "create_candidate", "update_candidate", "create_driver", "update_driver",
        "update_candidate_application", "create_vehicle", "update_vehicle",
        "assign_driver_to_vehicle", "unassign_driver_from_vehicle",
        # messages out
        "send_application", "send_consents", "send_sms",
        # paid screening and drug tests
        "run_mvr", "run_psp", "order_tazworks_mvr", "order_starpoint_mvr",
        "order_accusource_mvr", "order_accusource_drug_test",
        "order_i3screen_drug_test", "schedule_i3screen_drug_test",
        "order_quest_drug_test", "cancel_quest_drug_test",
        "order_medstop_drug_test",
        "cancel_medstop_test_request", "schedule_drug_test",
        "refresh_mvr_status", "refresh_psp",
        # documents
        "upload_document", "update_document", "create_document",
        "create_document_file", "link_document", "delete_document",
        "delete_document_label",
    }
)  # fmt: skip


def _delete_operations(committed) -> set[str]:
    return {
        t["operation_id"]
        for t in committed["tools"]
        if t["operation_id"].startswith("delete_")
    }


class TestTheFirstPassIsComplete:
    def test_every_operation_in_it_exists(self, tools):
        assert sorted(FIRST_PASS_OPERATIONS - tools.keys()) == []

    def test_each_has_a_valid_brief(self, generator, committed, tools):
        scoped = {
            "tools": [
                t
                for t in committed["tools"]
                if t["operation_id"] in FIRST_PASS_OPERATIONS
                or t["operation_id"].startswith("delete_")
            ]
        }

        assert generator.brief_problems(scoped) == {}

    def test_each_agent_facing_parameter_is_described(self, generator, committed):
        scoped = {
            "tools": [
                t
                for t in committed["tools"]
                if t["operation_id"] in FIRST_PASS_OPERATIONS
                or t["operation_id"].startswith("delete_")
            ]
        }

        assert generator.undescribed_parameters(scoped) == {}

    def test_every_delete_is_in_the_pass(self, committed):
        """A delete added later arrives without a brief; this names it."""
        deletes = _delete_operations(committed)

        assert len(deletes) >= 30
        assert all(
            "brief" in t for t in committed["tools"] if t["operation_id"] in deletes
        )

    def test_a_delete_brief_says_whether_it_can_be_undone(self, tools):
        """The question a model has to answer before it calls one."""
        offenders = [
            op
            for op, tool in tools.items()
            if op.startswith("delete_")
            and not any(
                word in tool["brief"].lower()
                for word in (
                    "permanent",
                    "undo",
                    "archives",
                    "re-create",
                    "gone",
                    "lost",
                    "stays",
                )
            )
        ]

        assert offenders == []

    def test_a_licence_expiry_names_the_document_it_belongs_to(self, tools):
        for op in (
            "create_candidate",
            "update_candidate",
            "create_driver",
            "update_driver",
        ):
            text = tools[op]["parameters_json_schema"]["properties"]["license_expiry"][
                "description"
            ]
            assert "CDL" in text and "medical" in text.lower(), op

    def test_a_document_expiry_says_it_is_that_documents(self, tools):
        text = tools["update_document"]["parameters_json_schema"]["properties"][
            "expiry_date"
        ]["description"]

        assert "Medical Card" in text and "license_expiry" in text


def _enum_values(node: Any):
    """Every enum value anywhere under *node*, whether or not it is nullable."""
    if isinstance(node, dict):
        yield from node.get("enum", [])
        for child in node.values():
            yield from _enum_values(child)
    elif isinstance(node, list):
        for child in node:
            yield from _enum_values(child)


class TestServerOwnedFieldsAreAbsentFromTheCommittedManifest:
    _HIRING_STEPS = {
        "application_status", "drug_test_status", "contract_status",
        "orientation_status", "road_test_status", "hired_date", "contact_attempts",
    }  # fmt: skip

    @pytest.mark.parametrize(
        "operation_id",
        ["create_candidate", "update_candidate", "create_driver", "update_driver"],
    )
    def test_the_pipeline_fields_are_not_offered(self, tools, operation_id):
        offered = set(tools[operation_id]["parameters_json_schema"]["properties"])

        assert offered & self._HIRING_STEPS == set()

    @pytest.mark.parametrize(
        "operation_id",
        ["create_candidate", "update_candidate", "create_driver", "update_driver"],
    )
    def test_status_cannot_be_terminated_or_archived(self, tools, operation_id):
        status = tools[operation_id]["parameters_json_schema"]["properties"]["status"]
        values = set(_enum_values(status))

        assert values and values.isdisjoint({"terminated", "archived"})

    def test_the_date_of_hire_stays_open(self, tools):
        """Nothing in the platform writes it; it is a fact a recruiter states."""
        for op in (
            "create_driver",
            "update_driver",
            "create_candidate",
            "update_candidate",
        ):
            assert "date_of_hire" in tools[op]["parameters_json_schema"]["properties"]

    def test_the_consents_are_not_offered_on_the_application(self, tools):
        from src.api.v1.agent_person_fields import PROTECTED_APPLICATION_FIELDS

        offered = set(
            tools["update_candidate_application"]["parameters_json_schema"][
                "properties"
            ]
        )

        assert offered & PROTECTED_APPLICATION_FIELDS == set()
        assert "dot_medical_expiration" in offered

    @pytest.mark.parametrize("operation_id", ["send_application", "send_consents"])
    def test_sms_is_not_offered_on_the_application_links(self, tools, operation_id):
        body = tools[operation_id]["parameters_json_schema"]["properties"]["body"]
        fields = {
            name for branch in body["anyOf"] for name in branch.get("properties", {})
        }

        assert fields == {"send_email"}

    def test_the_dedicated_sms_tool_is_still_there(self, tools):
        assert "send_sms" in tools
        assert "sms_type" in tools["send_sms"]["parameters_json_schema"]["properties"]

    def test_a_document_reviewer_cannot_be_named_by_an_agent(self, tools):
        offered = set(tools["update_document"]["parameters_json_schema"]["properties"])

        assert offered.isdisjoint({"reviewed_by_id", "validation_errors"})


class TestOneSpellingOfArchive:
    def test_the_post_twin_is_not_a_tool(self, tools):
        assert "archive_driver_post" not in tools
        assert "archive_driver" in tools

    def test_the_post_route_still_works_for_the_web_app(self):
        from fastapi.routing import APIRoute

        from src.main import app

        (route,) = [
            r
            for r in app.routes
            if isinstance(r, APIRoute) and r.operation_id == "archive_driver_post"
        ]

        assert route.path == "/api/v1/carriers/{client_id}/drivers/{driver_id}/archive"
        assert "POST" in route.methods
        assert not [t for t in route.tags or [] if str(t).startswith("agent:")]
        # An untagged route governs nothing, so it declares no action.
        assert declarations.declared_action(route.openapi_extra) is None


class TestWebAppOnlyRoutesStillWork:
    """Taken off the agent surface, not removed: the web app still calls them."""

    @pytest.mark.parametrize(
        ("operation_id", "path"),
        [
            (
                "create_medstop_test_request",
                "/api/v1/carriers/{client_id}/candidates/{candidate_id}"
                "/drug-test/medstop/create-test-request",
            ),
            (
                "presign_incident_attachment_upload",
                "/api/v1/carriers/{client_id}/compliance"
                "/incidents/{incident_id}/attachments/presign",
            ),
        ],
    )
    def test_the_route_is_mounted_and_untagged(self, operation_id, path):
        from fastapi.routing import APIRoute

        from src.main import app

        (route,) = [
            r
            for r in app.routes
            if isinstance(r, APIRoute) and r.operation_id == operation_id
        ]

        assert route.path == path
        assert "POST" in route.methods
        assert not [t for t in route.tags or [] if str(t).startswith("agent:")]
        assert declarations.declared_action(route.openapi_extra) is None


# ---------------------------------------------------------------------------
# Enforcement: no gaps, switches on
# ---------------------------------------------------------------------------

#: Every agent domain. A domain that lost all its operations (a tag renamed, a
#: router unmounted) would otherwise pass coverage by being empty.
AGENT_DOMAINS = (
    "compliance",
    "docs_esign",
    "driver_ops",
    "esign",
    "fleet",
    "hiring",
    "inbox",
    "safety",
    "settings",
    "tasks",
    "user_prefs",
)


@pytest.fixture(scope="module")
def live(generator) -> dict[str, Any]:
    """The manifest as the running app would generate it today."""
    from src.main import app

    built, unusable = generator.build_manifest(
        app.openapi(), generator.file_response_operation_ids(app)
    )
    assert unusable == []
    return built


def _listing(failures: list[str]) -> str:
    return (
        f"{len(failures)} agent-facing gap(s). Declare each on its route with "
        "agent_action(..., brief=..., params={...}) or agent_brief(...) "
        "(src/api/agent_action.py); check with `python "
        "scripts/generate_agent_tool_manifest.py --coverage`:\n  "
        + "\n  ".join(failures)
    )


class TestEveryAgentOperationIsBriefedAndDescribed:
    def test_the_enforcement_switches_are_on(self, generator):
        """Turning one off is how a gap gets in quietly; fix the gap instead."""
        assert generator.BRIEFS_ENFORCED, (
            "BRIEFS_ENFORCED was switched off in scripts/"
            "generate_agent_tool_manifest.py. Write the missing briefs instead "
            "(--coverage lists them)."
        )
        assert generator.PARAM_DESCRIPTIONS_ENFORCED, (
            "PARAM_DESCRIPTIONS_ENFORCED was switched off in scripts/"
            "generate_agent_tool_manifest.py. Describe the missing parameters "
            "instead (--coverage lists them)."
        )

    def test_the_live_app_has_no_gap(self, generator, live):
        failures = generator.enforcement_failures(live, briefs=True, params=True)

        assert not failures, _listing(failures)

    def test_the_committed_manifest_has_no_gap(self, generator, committed):
        failures = generator.enforcement_failures(committed, briefs=True, params=True)

        assert not failures, _listing(failures)

    def test_the_committed_manifest_carries_the_live_briefs(self, live, tools):
        """A brief edited on a route reaches the manifest only when regenerated."""
        stale = sorted(
            t["operation_id"]
            for t in live["tools"]
            if tools.get(t["operation_id"], {}).get("brief") != t.get("brief")
        )
        missing = sorted(set(tools) ^ {t["operation_id"] for t in live["tools"]})

        assert not stale and not missing, (
            "artifacts/agent_tool_manifest.json is out of date: run `python "
            f"scripts/generate_agent_tool_manifest.py`. Stale briefs: {stale}. "
            f"Operations only on one side: {missing}."
        )

    @pytest.mark.parametrize("domain", AGENT_DOMAINS)
    def test_every_domain_still_has_operations(self, live, domain):
        count = sum(1 for t in live["tools"] if domain in t["agent_domains"])

        assert count >= 3, f"agent domain {domain!r} has {count} operations"

    def test_a_removed_brief_or_description_names_the_operation(self, generator, live):
        """What a contributor sees when they forget one."""
        broken = json.loads(json.dumps(live))
        victim = broken["tools"][0]
        victim["brief"] = None
        other = next(
            t
            for t in broken["tools"][1:]
            if t["parameters_json_schema"].get("properties")
        )
        name = next(iter(other["parameters_json_schema"]["properties"]))
        other["parameters_json_schema"]["properties"][name].pop("description", None)

        failures = generator.enforcement_failures(broken, briefs=True, params=True)
        text = _listing(failures)

        assert any(f.startswith(f"{victim['operation_id']}: ") for f in failures)
        assert any(f.startswith(f"{other['operation_id']}: ") for f in failures)
        assert victim["operation_id"] in text and "--coverage" in text


# ---------------------------------------------------------------------------
# Content rules the briefs follow
# ---------------------------------------------------------------------------


class TestABriefSaysWhatAModelMustKnow:
    def test_a_write_that_messages_someone_says_so(self, tools):
        """The sends are the ones a model must not make without being asked."""
        for op in (
            "send_pev_request",
            "send_all_pev_requests",
            "send_insurance_notification",
        ):
            assert "EMAIL" in tools[op]["brief"], op

    def test_a_paid_or_credit_spending_brief_says_so(self, tools):
        assert "PAID" in tools["query_clearinghouse_check"]["brief"]
        assert "credits" in tools["ai_cdl_review"]["brief"]
        assert "credits" in tools["ai_review_step"]["brief"]

    def test_the_legacy_medstop_alias_is_not_a_tool(self, tools):
        """Two PAID order tools for one action: only the canonical one is offered."""
        assert "order_medstop_drug_test" in tools
        assert "create_medstop_test_request" not in tools

    def test_the_web_app_upload_helper_is_not_a_tool(self, tools):
        """A model cannot POST to S3; it attaches with upload_incident_attachment."""
        assert "upload_incident_attachment" in tools
        assert "presign_incident_attachment_upload" not in tools

    def test_settings_and_preferences_say_whose_they_are(self, committed):
        """The carrier's, or the signed-in user's own: mixing them up changes the
        wrong person's setting."""
        scope_words = (
            "carrier-wide",
            "carrier wide",
            "your own",
            "your ",
            "this carrier",
        )
        writes = [
            t
            for t in committed["tools"]
            if {"settings", "user_prefs"} & set(t["agent_domains"])
            and t["method"].upper() != "GET"
        ]

        offenders = [
            t["operation_id"]
            for t in writes
            if not any(w in t["brief"].lower() for w in scope_words)
        ]

        assert writes
        assert offenders == []

    def test_per_user_preferences_say_they_are_your_own(self, committed):
        prefs = [t for t in committed["tools"] if "user_prefs" in t["agent_domains"]]

        offenders = [
            t["operation_id"]
            for t in prefs
            if t["operation_id"] != "list_notification_events"
            and "own" not in t["brief"].lower()
        ]

        assert prefs
        assert offenders == []
