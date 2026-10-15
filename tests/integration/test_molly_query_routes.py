"""Molly Query routes against SQLite, with a small catalog built from real models.

Two carriers, never a cross-tenant row; 403 without the entity permission; 422
bodies a model can act on; per-company status on the cross-company route; one
audit row per query with no result values in it.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier, UserClientMembership
from fleetmule_core.models.carrier_permission import CarrierPermission
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.carrier_role_permission import CarrierRolePermission
from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from sqlalchemy import select

from tests.conftest import give_carrier_access
from tests.unit.molly_query.support import build_catalog

# Fake names only. The marker proves result values never reach the audit trail.
MARKER = "Zephyrine"


@pytest.fixture(autouse=True)
def _small_catalog(monkeypatch):
    monkeypatch.setattr("src.services.molly_query.catalog.get_catalog", build_catalog)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db, usdot: str, name: str) -> Carrier:
    carrier = Carrier(name=name, usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _driver(db, carrier, first, status=DriverStatus.active, notes=None):
    driver = Driver(
        client_id=carrier.id,
        first_name=first,
        last_name="Testwell",
        email=f"{first.lower()}@example.invalid",
        status=status,
        notes=notes,
    )
    await driver.save(db)
    return driver


async def _document(db, carrier, driver, filename):
    doc = EntityDocument(
        client_id=carrier.id,
        entity_type="driver",
        entity_id=driver.id,
        document_type="CDL",
    )
    await doc.save(db)
    await EntityDocumentFile(
        document_id=doc.id,
        s3_key=f"secret/{filename}",
        filename=filename,
        mime_type="application/pdf",
        size_bytes=100,
    ).save(db)
    return doc


async def _custom_role(db, carrier, name, keys):
    role = CarrierRole(name=name, carrier_id=carrier.id)
    await role.save(db)
    for key in keys:
        perm = (
            await db.execute(
                select(CarrierPermission).where(CarrierPermission.key == key)
            )
        ).scalar_one()
        db.add(
            CarrierRolePermission(
                carrier_role_id=role.id, carrier_permission_id=perm.id
            )
        )
    await db.flush()


async def _join(db, user, carrier, role, actor):
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )


@pytest_asyncio.fixture
async def world(db, test_user, admin_user):
    """test_user owns A, holds only documents.read in B, and is outside C."""
    a = await _carrier(db, "9100001", "Alpha Haulage")
    b = await _carrier(db, "9100002", "Bravo Freight")
    c = await _carrier(db, "9100003", "Charlie Lines")
    for carrier in (a, b, c):
        await give_carrier_access(db, admin_user, carrier)
    await give_carrier_access(db, test_user, a)
    await _custom_role(db, b, "docs_only", ["documents.read"])
    await _join(db, test_user, b, "docs_only", admin_user)

    da = await _driver(db, a, MARKER, notes="private note")
    await _driver(db, a, "Alaric")
    await _driver(db, a, "Archie", status=DriverStatus.archived)
    db_b = await _driver(db, b, "Bertram")
    dc = await _driver(db, c, "Cordelia")
    await _document(db, a, da, "a-cdl.pdf")
    await _document(db, b, db_b, "b-cdl.pdf")
    await _document(db, c, dc, "c-cdl.pdf")
    return {"a": a, "b": b, "c": c}


def _url(carrier) -> str:
    return f"/api/v1/carriers/{carrier.id}/query"


class TestSingleCompanyQuery:
    async def test_returns_only_the_carriers_rows_without_archived(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"], "limit": 50},
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text
        names = {row["first_name"] for row in r.json()["rows"]}
        assert names == {MARKER, "Alaric"}
        assert r.json()["total"] == 2
        assert r.json()["truncated"] is False

    async def test_a_page_of_200_rows_is_accepted_and_201_is_not(
        self, client, world, test_token
    ):
        ok = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"], "limit": 200},
            headers=_auth(test_token),
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["total"] == 2 and ok.json()["truncated"] is False
        too_many = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "limit": 201},
            headers=_auth(test_token),
        )
        assert too_many.status_code == 422

    async def test_via_scoped_entity_never_leaks_other_tenants(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "document_files"},
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text
        assert [row["filename"] for row in r.json()["rows"]] == ["a-cdl.pdf"]

    async def test_has_filter_stays_inside_the_tenant(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "select": ["first_name"],
                "where": [{"has": "documents", "where": []}],
            },
            headers=_auth(test_token),
        )
        assert [row["first_name"] for row in r.json()["rows"]] == [MARKER]

    async def test_negated_has_finds_drivers_without_documents(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "select": ["first_name"],
                "where": [{"has": "documents", "negate": True}],
            },
            headers=_auth(test_token),
        )
        assert [row["first_name"] for row in r.json()["rows"]] == ["Alaric"]

    async def test_grouped_counts_and_total_are_groups(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "group_by": ["status"],
                "aggregates": [{"fn": "count"}],
            },
            headers=_auth(test_token),
        )
        body = r.json()
        assert body["rows"] == [{"status": "active", "count": 2}]
        assert body["total"] == 1

    async def test_time_bucket_runs_on_sqlite(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "group_by": [{"field": "date_of_hire", "bucket": "month"}],
                "aggregates": [{"fn": "count"}],
            },
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text

    async def test_derived_field_is_selectable(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "select": ["full_name", "has_notes"],
                "where": [{"field": "has_notes", "op": "eq", "value": True}],
            },
            headers=_auth(test_token),
        )
        assert r.json()["rows"] == [
            {"full_name": f"{MARKER} Testwell", "has_notes": True}
        ]

    async def test_paging_reports_truncation(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "limit": 1},
            headers=_auth(test_token),
        )
        body = r.json()
        assert body["truncated"] is True and body["next_offset"] == 1
        assert body["total"] == 2

    async def test_percentile_is_422_on_sqlite(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "document_files",
                "aggregates": [{"fn": "median", "field": "size_bytes"}],
            },
            headers=_auth(test_token),
        )
        assert r.status_code == 422
        assert r.json()["detail"]["error"] == "bad_op"

    async def test_body_cannot_redirect_to_another_company(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "client_id": world["c"].id},
            headers=_auth(test_token),
        )
        assert r.status_code == 422

    async def test_other_carrier_path_without_membership_is_refused(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["c"]), json={"entity": "drivers"}, headers=_auth(test_token)
        )
        assert r.status_code in (403, 404)
        assert "Cordelia" not in r.text

    async def test_missing_entity_permission_is_403(self, client, world, test_token):
        r = await client.post(
            _url(world["b"]), json={"entity": "drivers"}, headers=_auth(test_token)
        )
        assert r.status_code == 403
        assert "Bertram" not in r.text

    async def test_permitted_entity_in_the_same_carrier_still_works(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["b"]), json={"entity": "documents"}, headers=_auth(test_token)
        )
        assert r.status_code == 200, r.text
        assert r.json()["total"] == 1

    async def test_unauthenticated_is_rejected(self, client, world):
        r = await client.post(_url(world["a"]), json={"entity": "drivers"})
        assert r.status_code in (401, 403)

    async def test_unknown_field_422_lists_valid_fields(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["nope"]},
            headers=_auth(test_token),
        )
        detail = r.json()["detail"]
        assert r.status_code == 422
        assert detail["error"] == "unknown_field"
        assert detail["entity"] == "drivers" and detail["field"] == "nope"
        assert "first_name" in detail["valid"]
        assert "email" not in detail["valid"]
        assert detail["message"]

    async def test_unknown_entity_422_lists_entities(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]), json={"entity": "nope"}, headers=_auth(test_token)
        )
        detail = r.json()["detail"]
        assert detail["error"] == "unknown_entity"
        assert set(detail["valid"]) == {"drivers", "documents", "document_files"}

    @pytest.mark.parametrize("column", ["email", "notes", "date_of_birth"])
    async def test_never_columns_are_not_allowed(
        self, client, world, test_token, column
    ):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "where": [{"field": column, "op": "not_null"}],
            },
            headers=_auth(test_token),
        )
        assert r.status_code == 422
        assert r.json()["detail"]["error"] == "not_allowed"


class TestExport:
    async def _many_drivers(self, db, carrier, n):
        for i in range(n):
            await _driver(db, carrier, f"Exporter{i:03d}")

    async def test_export_returns_every_row_past_the_inline_page(
        self, client, db, world, test_token
    ):
        await self._many_drivers(db, world["a"], 60)
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"], "export": True},
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["rows"]) == 62 and body["total"] == 62
        assert body["truncated"] is False and body["next_offset"] is None
        assert body["export"]["status"] == "ready"
        assert body["export"]["file_name"].startswith("drivers-")
        assert body["export"]["file_name"].endswith(".xlsx")

    async def test_limit_and_offset_are_ignored(self, client, db, world, test_token):
        await self._many_drivers(db, world["a"], 5)
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "limit": 1, "offset": 3, "export": True},
            headers=_auth(test_token),
        )
        assert len(r.json()["rows"]) == 7

    async def test_a_plain_query_has_no_export_block(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]), json={"entity": "drivers"}, headers=_auth(test_token)
        )
        assert r.json()["export"] is None

    async def test_export_stays_inside_the_tenant_and_leaves_archived_out(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"], "export": True},
            headers=_auth(test_token),
        )
        names = {row["first_name"] for row in r.json()["rows"]}
        assert names == {MARKER, "Alaric"}

    async def test_export_without_the_entity_permission_is_403(
        self, client, world, test_token
    ):
        r = await client.post(
            _url(world["b"]),
            json={"entity": "drivers", "export": True},
            headers=_auth(test_token),
        )
        assert r.status_code == 403

    async def test_export_refuses_never_columns(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["email"], "export": True},
            headers=_auth(test_token),
        )
        assert r.status_code == 422
        assert r.json()["detail"]["error"] == "not_allowed"
        assert "example.invalid" not in r.text

    async def test_cap_truncates_and_says_so(
        self, client, db, world, test_token, monkeypatch
    ):
        monkeypatch.setattr("src.services.molly_query.compiler.EXPORT_ROW_CAP", 3)
        await self._many_drivers(db, world["a"], 6)
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"], "export": True},
            headers=_auth(test_token),
        )
        body = r.json()
        assert len(body["rows"]) == 3 and body["total"] == 8
        assert body["truncated"] is True and body["next_offset"] is None
        assert body["export"]["status"] == "ready"

    async def test_grouped_export(self, client, world, test_token):
        r = await client.post(
            _url(world["a"]),
            json={
                "entity": "drivers",
                "group_by": ["status"],
                "aggregates": [{"fn": "count"}],
                "export": True,
            },
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text
        assert r.json()["export"]["status"] == "ready"
        assert r.json()["rows"]

    async def test_export_is_audited_with_counts_only(
        self, client, db, world, test_token
    ):
        await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"], "export": True},
            headers=_auth(test_token),
        )
        rows = (
            (
                await db.execute(
                    select(AuditLog).where(AuditLog.action == "molly_query.run")
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1
        meta = rows[0].metadata_
        assert meta["row_count"] == 2 and meta["query"]["export"] is True
        assert MARKER not in str(meta)

    async def test_cross_company_export_shares_one_cap(
        self, client, db, world, test_user, test_token, monkeypatch
    ):
        monkeypatch.setattr("src.services.molly_query.compiler.EXPORT_ROW_CAP", 3)
        monkeypatch.setattr("src.services.molly_query.engine.EXPORT_ROW_CAP", 3)
        d = await _carrier(db, "9100004", "Delta Carriers")
        await give_carrier_access(db, test_user, d)
        for i in range(4):
            await _driver(db, d, f"Delta{i}")
        r = await client.post(
            "/api/v1/query",
            json={
                "companies": [world["a"].id, d.id],
                "query": {
                    "entity": "drivers",
                    "select": ["first_name"],
                    "export": True,
                },
            },
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text
        by_id = {x["client_id"]: x["response"] for x in r.json()["results"]}
        assert len(by_id[world["a"].id]["rows"]) == 2
        assert len(by_id[d.id]["rows"]) == 1
        assert by_id[d.id]["truncated"] is True
        assert by_id[d.id]["export"]["status"] == "ready"


class TestAuditTrail:
    async def test_one_row_per_query_without_result_values(
        self, client, db, world, test_token
    ):
        r = await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["first_name"]},
            headers=_auth(test_token),
        )
        assert r.status_code == 200
        rows = (
            (
                await db.execute(
                    select(AuditLog).where(AuditLog.action == "molly_query.run")
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1
        entry = rows[0]
        assert entry.client_id == world["a"].id
        meta = entry.metadata_
        assert meta["entity"] == "drivers" and meta["row_count"] == 2
        assert meta["query"]["select"] == ["first_name"]
        assert "duration_ms" in meta and meta["outcome"] == "ok"
        assert MARKER not in str(meta) and "Alaric" not in str(meta)

    async def test_a_refused_query_is_audited_too(self, client, db, world, test_token):
        await client.post(
            _url(world["a"]),
            json={"entity": "drivers", "select": ["email"]},
            headers=_auth(test_token),
        )
        entry = (
            await db.execute(
                select(AuditLog).where(AuditLog.action == "molly_query.run")
            )
        ).scalar_one()
        assert entry.metadata_["outcome"] == "rejected"
        assert entry.metadata_["error"] == "not_allowed"


class TestCrossCompany:
    async def test_per_company_status(self, client, world, test_token):
        r = await client.post(
            "/api/v1/query",
            json={"query": {"entity": "drivers", "select": ["first_name"]}},
            headers=_auth(test_token),
        )
        assert r.status_code == 200, r.text
        by_id = {x["client_id"]: x for x in r.json()["results"]}
        assert set(by_id) == {world["a"].id, world["b"].id}
        assert by_id[world["a"].id]["status"] == "ok"
        assert by_id[world["b"].id]["status"] == "forbidden"
        assert by_id[world["b"].id]["response"] is None
        assert "Bertram" not in r.text

    async def test_non_member_company_is_forbidden_and_unnamed(
        self, client, world, test_token
    ):
        r = await client.post(
            "/api/v1/query",
            json={
                "companies": [world["c"].id, 999999],
                "query": {"entity": "drivers"},
            },
            headers=_auth(test_token),
        )
        results = r.json()["results"]
        assert [x["status"] for x in results] == ["forbidden", "forbidden"]
        assert all(x["company_name"] == "" for x in results)
        assert "Cordelia" not in r.text and "Charlie" not in r.text

    async def test_one_company_failing_does_not_stop_the_rest(
        self, client, world, test_token
    ):
        r = await client.post(
            "/api/v1/query",
            json={"query": {"entity": "documents"}},
            headers=_auth(test_token),
        )
        statuses = {x["client_id"]: x["status"] for x in r.json()["results"]}
        assert statuses == {world["a"].id: "ok", world["b"].id: "ok"}

    async def test_bad_query_is_an_error_status_with_guidance(
        self, client, world, test_token
    ):
        r = await client.post(
            "/api/v1/query",
            json={
                "companies": [world["a"].id],
                "query": {"entity": "drivers", "select": ["nope"]},
            },
            headers=_auth(test_token),
        )
        result = r.json()["results"][0]
        assert result["status"] == "error"
        assert "first_name" in result["error"]

    async def test_cap_reports_skipped(self, client, world, test_token):
        r = await client.post(
            "/api/v1/query",
            json={
                "companies": list(range(100000, 100060)),
                "query": {"entity": "drivers"},
            },
            headers=_auth(test_token),
        )
        body = r.json()
        assert len(body["results"]) == 50 and body["skipped"] == 10


class TestCatalogRoute:
    async def test_without_entity_is_a_compact_list(self, client, world, test_token):
        r = await client.get("/api/v1/query/catalog", headers=_auth(test_token))
        assert r.status_code == 200, r.text
        entities = {e["name"]: e for e in r.json()["entities"]}
        assert set(entities) == {"drivers", "documents", "document_files"}
        assert set(entities["drivers"]) == {
            "name",
            "description",
            "permission",
            "label_field",
        }

    async def test_entity_detail_lists_only_usable_fields(
        self, client, world, test_token
    ):
        r = await client.get(
            "/api/v1/query/catalog",
            params={"entity": "drivers"},
            headers=_auth(test_token),
        )
        body = r.json()
        names = {f["name"] for f in body["fields"]}
        assert {"first_name", "has_notes", "full_name", "status"} <= names
        assert not names & {"email", "notes", "date_of_birth"}
        status = next(f for f in body["fields"] if f["name"] == "status")
        assert "active" in status["enum_values"]
        assert (
            "contains"
            in next(f for f in body["fields"] if f["name"] == "first_name")["ops"]
        )
        assert [rel["name"] for rel in body["relations"]] == ["documents"]

    async def test_unknown_entity_is_422(self, client, world, test_token):
        r = await client.get(
            "/api/v1/query/catalog",
            params={"entity": "nope"},
            headers=_auth(test_token),
        )
        assert r.status_code == 422
        assert r.json()["detail"]["error"] == "unknown_entity"
