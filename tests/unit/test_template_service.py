"""Unit tests for TemplateService: detect_placeholders, build_context, compile_template."""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage, Vehicle, VehicleType
from fleetmule_core.services.docs.templates import TemplateService


@pytest.fixture
def service() -> TemplateService:
    return TemplateService()


@pytest.fixture
def sample_client() -> Client:
    return Client(
        id=1,
        name="Acme Trucking LLC",
        usdot_number="1234567",
        mc_number="MC-999888",
        address="123 Main St",
        city="Dallas",
        state="TX",
        zip_code="75201",
    )


@pytest.fixture
def sample_driver() -> Driver:
    from datetime import UTC, datetime

    return Driver(
        id=10,
        client_id=1,
        first_name="John",
        last_name="Doe",
        email="john.doe@example.com",
        phone="555-0100",
        license_number="TX123456",
        license_state="TX",
        license_class="A",
        license_expiry=datetime(2026, 6, 30, tzinfo=UTC),
        date_of_birth=datetime(1985, 3, 15, tzinfo=UTC),
        status="active",
        driver_type="company",
        has_password=False,
        lifecycle_stage=LifecycleStage.active,
        contact_attempts=0,
        application_progress=100,
    )


@pytest.fixture
def sample_vehicle() -> Vehicle:
    return Vehicle(
        id=5,
        client_id=1,
        unit_number="U-001",
        vin="1HGBH41JXMN109186",
        make="Kenworth",
        model="T680",
        year=2022,
        license_plate="ABC1234",
        type=VehicleType.tractor,
    )


# ===========================================================================
# detect_placeholders
# ===========================================================================


class TestDetectPlaceholders:
    def test_detect_single_placeholder(self, service):
        html = "<p>Hello {{company.name}}</p>"
        result = service.detect_placeholders(html)
        assert result == ["company.name"]

    def test_detect_multiple_unique_placeholders(self, service):
        html = "<p>{{company.name}} - {{driver.fullName}} - {{date.today}}</p>"
        result = service.detect_placeholders(html)
        assert result == ["company.name", "driver.fullName", "date.today"]

    def test_detect_deduplicated_placeholders(self, service):
        """Duplicate occurrences should appear only once in the result."""
        html = "<p>{{company.name}} and again {{company.name}}</p>"
        result = service.detect_placeholders(html)
        assert result == ["company.name"]

    def test_detect_no_placeholders(self, service):
        html = "<p>No placeholders here.</p>"
        result = service.detect_placeholders(html)
        assert result == []

    def test_detect_preserves_insertion_order(self, service):
        html = "{{vehicle.vin}} {{driver.firstName}} {{company.usdot}}"
        result = service.detect_placeholders(html)
        assert result == ["vehicle.vin", "driver.firstName", "company.usdot"]

    def test_detect_ignores_malformed_tokens(self, service):
        """Tokens without a dot separator should not be matched."""
        html = "{{nodot}} {{.missingkey}} {{category.}} valid: {{company.name}}"
        result = service.detect_placeholders(html)
        # Only 'company.name' matches the strict pattern
        assert "company.name" in result
        assert "nodot" not in result

    def test_detect_all_supported_categories(self, service):
        html = (
            "{{company.name}} {{driver.email}} {{vehicle.vin}} "
            "{{date.today}} {{agreement.title}} {{financial.leaseRate}} "
            "{{custom.signature}}"
        )
        result = service.detect_placeholders(html)
        assert len(result) == 7
        assert "company.name" in result
        assert "driver.email" in result
        assert "vehicle.vin" in result
        assert "date.today" in result
        assert "agreement.title" in result
        assert "financial.leaseRate" in result
        assert "custom.signature" in result

    def test_detect_empty_string(self, service):
        result = service.detect_placeholders("")
        assert result == []

    def test_detect_placeholders_in_attributes(self, service):
        """Placeholders can appear in HTML attribute values too."""
        html = '<input value="{{driver.firstName}}" />'
        result = service.detect_placeholders(html)
        assert result == ["driver.firstName"]


# ===========================================================================
# build_context
# ===========================================================================


class TestBuildContext:
    def test_company_fields_mapped(self, service, sample_client):
        ctx = service.build_context(client=sample_client)
        company = ctx["company"]
        assert company["name"] == "Acme Trucking LLC"
        assert company["usdot"] == "1234567"
        assert company["usdot_number"] == "1234567"
        assert company["mc_number"] == "MC-999888"
        assert company["address"] == "123 Main St"
        assert company["city"] == "Dallas"
        assert company["state"] == "TX"
        assert company["zip"] == "75201"
        assert company["zip_code"] == "75201"

    def test_driver_fields_mapped(self, service, sample_client, sample_driver):
        ctx = service.build_context(client=sample_client, driver=sample_driver)
        driver = ctx["driver"]
        assert driver["fullName"] == "John Doe"
        assert driver["firstName"] == "John"
        assert driver["lastName"] == "Doe"
        assert driver["licenseNumber"] == "TX123456"
        assert driver["licenseState"] == "TX"
        assert driver["licenseClass"] == "A"
        assert driver["licenseExpiry"] == "06/30/2026"
        assert driver["dateOfBirth"] == "03/15/1985"
        assert driver["email"] == "john.doe@example.com"
        assert driver["phone"] == "555-0100"

    def test_vehicle_fields_mapped(self, service, sample_client, sample_vehicle):
        ctx = service.build_context(client=sample_client, vehicle=sample_vehicle)
        vehicle = ctx["vehicle"]
        assert vehicle["vin"] == "1HGBH41JXMN109186"
        assert vehicle["unitNumber"] == "U-001"
        assert vehicle["make"] == "Kenworth"
        assert vehicle["model"] == "T680"
        assert vehicle["year"] == "2022"
        assert vehicle["licensePlate"] == "ABC1234"
        assert vehicle["type"] == "tractor"

    def test_date_fields_present(self, service, sample_client):
        from datetime import UTC, datetime

        ctx = service.build_context(client=sample_client)
        date = ctx["date"]
        now = datetime.now(UTC)
        assert date["year"] == str(now.year)
        assert date["month"] == str(now.month).zfill(2)
        assert date["day"] == str(now.day).zfill(2)
        assert "today" in date
        assert "iso" in date

    def test_agreement_fields_present(self, service, sample_client):
        ctx = service.build_context(client=sample_client)
        agreement = ctx["agreement"]
        assert "effectiveDate" in agreement
        assert "signatureDate" in agreement
        assert "title" in agreement

    def test_financial_passthrough(self, service, sample_client):
        financial = {"leaseRate": "1500.00", "depositAmount": "500.00"}
        ctx = service.build_context(client=sample_client, financial_fields=financial)
        assert ctx["financial"]["leaseRate"] == "1500.00"
        assert ctx["financial"]["depositAmount"] == "500.00"

    def test_custom_passthrough(self, service, sample_client):
        custom = {"signature": "John Doe", "witnessName": "Jane Smith"}
        ctx = service.build_context(client=sample_client, custom_fields=custom)
        assert ctx["custom"]["signature"] == "John Doe"
        assert ctx["custom"]["witnessName"] == "Jane Smith"

    def test_no_driver_gives_empty_dict(self, service, sample_client):
        ctx = service.build_context(client=sample_client)
        assert ctx["driver"] == {}

    def test_no_vehicle_gives_empty_dict(self, service, sample_client):
        ctx = service.build_context(client=sample_client)
        assert ctx["vehicle"] == {}

    def test_no_financial_gives_empty_dict(self, service, sample_client):
        ctx = service.build_context(client=sample_client)
        assert ctx["financial"] == {}

    def test_no_custom_gives_empty_dict(self, service, sample_client):
        ctx = service.build_context(client=sample_client)
        assert ctx["custom"] == {}

    def test_driver_with_none_fields(self, service, sample_client):
        """Driver with sparse fields should produce empty strings, not crash."""
        sparse_driver = Driver(
            id=99,
            client_id=1,
            first_name="Alice",
            last_name="Smith",
            status="active",
            driver_type="company",
            has_password=False,
            lifecycle_stage=LifecycleStage.lead,
            contact_attempts=0,
            application_progress=0,
        )
        ctx = service.build_context(client=sample_client, driver=sparse_driver)
        driver = ctx["driver"]
        assert driver["fullName"] == "Alice Smith"
        assert driver["licenseNumber"] == ""
        assert driver["licenseExpiry"] == ""
        assert driver["dateOfBirth"] == ""

    def test_client_with_none_optional_fields(self, service):
        """Client with missing optional fields should produce empty strings."""
        minimal_client = Client(
            id=2,
            name="Minimal Co",
            usdot_number="9999",
        )
        ctx = service.build_context(client=minimal_client)
        company = ctx["company"]
        assert company["name"] == "Minimal Co"
        assert company["mc_number"] == ""
        assert company["address"] == ""
        assert company["city"] == ""


# ===========================================================================
# compile_template
# ===========================================================================


class TestCompileTemplate:
    def test_compile_all_resolved(self, service):
        html = "<p>{{company.name}} - {{driver.fullName}}</p>"
        context = {
            "company": {"name": "Acme LLC"},
            "driver": {"fullName": "John Doe"},
        }
        compiled, unresolved = service.compile_template(html, context)
        assert "Acme LLC" in compiled
        assert "John Doe" in compiled
        assert unresolved == []

    def test_compile_missing_field_left_as_is(self, service):
        html = "<p>{{company.name}} {{driver.missingField}}</p>"
        context = {
            "company": {"name": "Acme LLC"},
            "driver": {},
        }
        compiled, unresolved = service.compile_template(html, context)
        assert "Acme LLC" in compiled
        assert "{{driver.missingField}}" in compiled
        assert "driver.missingField" in unresolved

    def test_compile_missing_category_left_as_is(self, service):
        html = "<p>{{unknown.field}}</p>"
        context = {}
        compiled, unresolved = service.compile_template(html, context)
        assert "{{unknown.field}}" in compiled
        assert "unknown.field" in unresolved

    def test_compile_empty_html(self, service):
        compiled, unresolved = service.compile_template("", {})
        assert compiled == ""
        assert unresolved == []

    def test_compile_no_placeholders(self, service):
        html = "<p>Plain text without placeholders.</p>"
        context = {"company": {"name": "Acme"}}
        compiled, unresolved = service.compile_template(html, context)
        assert compiled == html
        assert unresolved == []

    def test_compile_partial_context(self, service):
        """Some placeholders resolved, some not."""
        html = "{{company.name}} {{vehicle.vin}} {{financial.leaseRate}}"
        context = {
            "company": {"name": "Acme"},
            "vehicle": {},
            "financial": {"leaseRate": "1500.00"},
        }
        compiled, unresolved = service.compile_template(html, context)
        assert "Acme" in compiled
        assert "1500.00" in compiled
        assert "{{vehicle.vin}}" in compiled
        assert "vehicle.vin" in unresolved

    def test_compile_multiple_occurrences_resolved(self, service):
        """Each occurrence of the same placeholder is replaced."""
        html = "{{company.name}} and {{company.name}} again."
        context = {"company": {"name": "Acme"}}
        compiled, unresolved = service.compile_template(html, context)
        assert compiled == "Acme and Acme again."
        assert unresolved == []

    def test_compile_date_fields(self, service):
        from datetime import UTC, datetime

        html = "Date: {{date.today}} Year: {{date.year}}"
        now = datetime.now(UTC)
        context = {
            "date": {
                "today": now.strftime("%m/%d/%Y"),
                "year": str(now.year),
            }
        }
        compiled, unresolved = service.compile_template(html, context)
        assert str(now.year) in compiled
        assert unresolved == []

    def test_compile_full_context_via_build_context(
        self, service, sample_client, sample_driver, sample_vehicle
    ):
        """Integration-style: build context then compile."""
        html = (
            "Company: {{company.name}}, "
            "Driver: {{driver.fullName}}, "
            "VIN: {{vehicle.vin}}, "
            "Today: {{date.today}}, "
            "Custom: {{custom.note}}"
        )
        context = service.build_context(
            client=sample_client,
            driver=sample_driver,
            vehicle=sample_vehicle,
            custom_fields={"note": "Test note"},
        )
        compiled, unresolved = service.compile_template(html, context)
        assert "Acme Trucking LLC" in compiled
        assert "John Doe" in compiled
        assert "1HGBH41JXMN109186" in compiled
        assert "Test note" in compiled
        # date.today is generated at call time — just check it's not still a token
        assert "{{date.today}}" not in compiled
        assert unresolved == []

    def test_compile_does_not_crash_on_none_context(self, service):
        """Passing a completely empty context must not raise."""
        html = "{{company.name}}"
        compiled, unresolved = service.compile_template(html, {})
        assert "{{company.name}}" in compiled
        assert "company.name" in unresolved
