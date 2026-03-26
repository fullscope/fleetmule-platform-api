import time
from typing import Any
from urllib.parse import quote

import httpx
import structlog

from src.schemas.compliance import BasicScoreItem
from src.schemas.research import CarrierDossier
from src.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

BASIC_THRESHOLDS: dict[str, int] = {
    "Unsafe Driving": 65,
    "HOS Compliance": 65,
    "Hours-of-Service Compliance": 65,
    "Driver Fitness": 80,
    "Controlled Substances/Alcohol": 80,
    "Controlled Substances": 80,
    "Drugs/Alcohol": 80,
    "Vehicle Maintenance": 80,
    "Vehicle Maint.": 80,
    "Hazardous Materials Compliance": 80,
    "Hazmat Compliance": 80,
    "Crash Indicator": 65,
}

BASIC_THRESHOLDS_PASSENGER: dict[str, int] = {
    "Unsafe Driving": 60,
    "HOS Compliance": 60,
    "Hours-of-Service Compliance": 60,
    "Driver Fitness": 75,
    "Controlled Substances/Alcohol": 75,
    "Controlled Substances": 75,
    "Drugs/Alcohol": 75,
    "Vehicle Maintenance": 75,
    "Vehicle Maint.": 75,
    "Hazardous Materials Compliance": 75,
    "Hazmat Compliance": 75,
    "Crash Indicator": 60,
}

BASIC_KEY_MAP: dict[str, str] = {
    "Unsafe Driving": "unsafe_driving",
    "HOS Compliance": "hos_compliance",
    "Hours-of-Service Compliance": "hos_compliance",
    "Driver Fitness": "driver_fitness",
    "Controlled Substances/Alcohol": "controlled_substances",
    "Controlled Substances": "controlled_substances",
    "Drugs/Alcohol": "controlled_substances",
    "Vehicle Maintenance": "vehicle_maintenance",
    "Vehicle Maint.": "vehicle_maintenance",
    "Hazardous Materials Compliance": "hazmat_compliance",
    "Hazmat Compliance": "hazmat_compliance",
    "Crash Indicator": "crash_indicator",
}


class SimpleCache:
    def __init__(self, ttl_seconds: int = 3600):
        self.cache: dict[str, tuple[Any, float]] = {}
        self.ttl = ttl_seconds

    def get(self, key: str) -> Any | None:
        if key in self.cache:
            value, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                return value
            else:
                del self.cache[key]
        return None

    def set(self, key: str, value: Any):
        self.cache[key] = (value, time.time())


class FMCSAService:
    def __init__(self):
        self.base_url = "https://mobile.fmcsa.dot.gov/qc/services"
        self.web_key = settings.FMCSA_WEBKEY
        self.cache = SimpleCache(ttl_seconds=3600)

    async def _request(self, path: str) -> Any | None:
        if not self.web_key:
            logger.warning("FMCSA_WEBKEY is not set.")
            return None

        # Build url and key
        separator = "&" if "?" in path else "?"
        url = f"{self.base_url}/{path}{separator}webKey={self.web_key}"

        cached = self.cache.get(url)
        if cached is not None:
            return cached

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()

            if "content" in data:
                result = data["content"]
            else:
                result = data

            self.cache.set(url, result)
            return result
        except Exception as e:
            logger.error("FMCSA API error", path=path, error=str(e))
            raise

    async def _fetch_socrata_contact(self, dot_number: str) -> dict | None:
        """Fetch carrier contact info (email, fax, cell) from Socrata Census File."""
        cache_key = f"socrata_contact_{dot_number}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        url = "https://data.transportation.gov/resource/az4n-8mr2.json"
        params = {"dot_number": dot_number, "$limit": "1"}
        headers = {}
        if settings.SOCRATA_APP_TOKEN:
            headers["X-App-Token"] = settings.SOCRATA_APP_TOKEN

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, params=params, headers=headers)
                response.raise_for_status()
                records = response.json()

            if records and isinstance(records, list):
                record = records[0]
                self.cache.set(cache_key, record)
                return record

            self.cache.set(cache_key, None)
            return None
        except Exception as e:
            logger.warning(
                "Socrata contact lookup failed", dot_number=dot_number, error=str(e)
            )
            return None

    async def _fetch_socrata_contacts_batch(
        self, dot_numbers: list[str]
    ) -> dict[str, dict]:
        """Fetch contact info for multiple DOT numbers in one Socrata call."""
        if not dot_numbers:
            return {}

        # Check cache first; only query uncached numbers
        result: dict[str, dict] = {}
        uncached: list[str] = []
        for dot in dot_numbers:
            cache_key = f"socrata_contact_{dot}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                result[dot] = cached
            else:
                uncached.append(dot)

        if not uncached:
            return result

        quoted = ", ".join(f"'{d}'" for d in uncached)
        where_clause = f"dot_number in ({quoted})"
        url = "https://data.transportation.gov/resource/az4n-8mr2.json"
        params = {"$where": where_clause, "$limit": str(len(uncached))}
        headers = {}
        if settings.SOCRATA_APP_TOKEN:
            headers["X-App-Token"] = settings.SOCRATA_APP_TOKEN

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, params=params, headers=headers)
                response.raise_for_status()
                records = response.json()

            if records and isinstance(records, list):
                for record in records:
                    dot = str(record.get("dot_number", ""))
                    if dot:
                        self.cache.set(f"socrata_contact_{dot}", record)
                        result[dot] = record

            # Cache None for any DOT numbers that returned no results
            for dot in uncached:
                if dot not in result:
                    self.cache.set(f"socrata_contact_{dot}", None)

            return result
        except Exception as e:
            logger.warning(
                "Socrata batch contact lookup failed",
                dot_numbers=dot_numbers,
                error=str(e),
            )
            return result

    async def get_carrier_by_dot(self, dot_number: str) -> CarrierDossier:
        data = await self._request(f"carriers/{dot_number}")

        # API may return a list of carriers; unwrap to first element
        if isinstance(data, list):
            data = data[0] if data else None

        # Fetch enrichment data
        basics = await self.get_carrier_basics(dot_number)
        cargo = await self.get_carrier_cargo(dot_number)

        dossier = self._parse_dossier(
            data,
            dot_number=dot_number,
            basics=basics,
            cargo=cargo,
        )

        try:
            contact = await self._fetch_socrata_contact(dot_number)
            if contact:
                dossier.email = contact.get("email_address")
                dossier.fax = contact.get("fax")
                dossier.cell_phone = contact.get("cell_phone")
        except Exception as e:
            logger.warning(
                "Socrata enrichment failed for DOT lookup",
                dot_number=dot_number,
                error=str(e),
            )

        return dossier

    async def get_carrier_by_mc(self, mc_number: str) -> CarrierDossier:
        # Sometimes FMCSA requires docket-number/{mc_number}
        data = await self._request(f"carriers/docket-number/{mc_number}")

        # API may return a list of carriers; unwrap to first element
        if isinstance(data, list):
            data = data[0] if data else None

        # We need dot_number to fetch enrichment data, which may be in the data payload
        dot_number = None
        if data:
            carrier_data = data.get("carrier", data) if isinstance(data, dict) else data
            if isinstance(carrier_data, dict):
                dot_number = str(carrier_data.get("dotNumber", ""))

        basics, cargo = {}, []
        if dot_number:
            basics = await self.get_carrier_basics(dot_number)
            cargo = await self.get_carrier_cargo(dot_number)

        dossier = self._parse_dossier(
            data,
            mc_number=mc_number,
            dot_number=dot_number if dot_number else None,
            basics=basics,
            cargo=cargo,
        )

        if dot_number:
            try:
                contact = await self._fetch_socrata_contact(dot_number)
                if contact:
                    dossier.email = contact.get("email_address")
                    dossier.fax = contact.get("fax")
                    dossier.cell_phone = contact.get("cell_phone")
            except Exception as e:
                logger.warning(
                    "Socrata enrichment failed for MC lookup",
                    mc_number=mc_number,
                    dot_number=dot_number,
                    error=str(e),
                )

        return dossier

    async def get_carriers_by_name(self, name: str) -> list[CarrierDossier]:
        encoded_name = quote(name.strip())
        data = await self._request(f"carriers/name/{encoded_name}")
        results = []
        if data:
            if isinstance(data, list):
                items = data
            else:
                items = []

            for item in items:
                carrier_data = (
                    item.get("carrier", item) if isinstance(item, dict) else item
                )
                dossier = self._parse_dossier(carrier_data)
                if dossier.legal_name or dossier.dot_number or dossier.mc_number:
                    results.append(dossier)
                if len(results) >= 10:
                    break

        if results:
            dot_numbers = [d.dot_number for d in results if d.dot_number]
            if dot_numbers:
                try:
                    contacts = await self._fetch_socrata_contacts_batch(dot_numbers)
                    for dossier in results:
                        if dossier.dot_number and dossier.dot_number in contacts:
                            contact = contacts[dossier.dot_number]
                            dossier.email = contact.get("email_address")
                            dossier.fax = contact.get("fax")
                            dossier.cell_phone = contact.get("cell_phone")
                except Exception as e:
                    logger.warning(
                        "Socrata enrichment failed for name search",
                        name=name,
                        error=str(e),
                    )

        return results

    async def get_carrier_basics(self, dot_number: str) -> dict:
        data = await self._request(f"carriers/{dot_number}/basics")
        if isinstance(data, dict):
            return data
        elif isinstance(data, list) and len(data) > 0:
            # The FMCSA API returns a list of BASIC category objects.
            # Wrap the full list so parse_basics_array can find all categories.
            return {"basicsArray": data}
        return {}

    async def get_carrier_cargo(self, dot_number: str) -> list[dict]:
        data = await self._request(f"carriers/{dot_number}/cargo-carried")
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "cargo" in data:
            return data["cargo"]
        return []

    def _parse_dossier(
        self,
        data: dict | None,
        dot_number: str | None = None,
        mc_number: str | None = None,
        basics: dict | None = None,
        cargo: list | None = None,
    ) -> CarrierDossier:
        dossier = CarrierDossier(dot_number=dot_number, mc_number=mc_number)
        if not data:
            return dossier

        # Extract carrier element if wrapped
        if "carrier" in data and isinstance(data["carrier"], dict):
            data = data["carrier"]

        dossier.dot_number = (
            str(data.get("dotNumber")) if data.get("dotNumber") else dossier.dot_number
        )
        dossier.mc_number = (
            str(data.get("docketNumber"))
            if data.get("docketNumber")
            else dossier.mc_number
        )
        dossier.ein = str(data.get("ein")) if data.get("ein") else None
        dossier.legal_name = data.get("legalName")
        dossier.dba_name = data.get("dbaName")

        # Entity status (A=Active, I=Inactive)
        status_code = data.get("statusCode")
        if status_code is not None:
            dossier.entity_status = (
                "active" if str(status_code).upper() == "A" else "inactive"
            )

        # Authority status from allowedToOperate
        allowed = data.get("allowedToOperate")
        if allowed is not None:
            dossier.authority_status = (
                "active" if str(allowed).upper() in ["Y", "YES", "TRUE"] else "inactive"
            )

        # Authority detail statuses
        dossier.common_authority_status = data.get("commonAuthorityStatus")
        dossier.contract_authority_status = data.get("contractAuthorityStatus")
        dossier.broker_authority_status = data.get("brokerAuthorityStatus")

        try:
            dossier.total_drivers = (
                int(data.get("totalDrivers")) if data.get("totalDrivers") else None
            )
        except (ValueError, TypeError):
            pass

        try:
            dossier.total_power_units = (
                int(data.get("totalPowerUnits"))
                if data.get("totalPowerUnits")
                else None
            )
        except (ValueError, TypeError):
            pass

        dossier.address = data.get("phyStreet")
        dossier.city = data.get("phyCity")
        dossier.state = data.get("phyState")
        dossier.zip = data.get("phyZipcode")
        dossier.country = data.get("phyCountry")
        dossier.phone = data.get("telephone")

        # Passenger carrier flag
        passenger = data.get("isPassengerCarrier")
        if passenger is not None:
            dossier.is_passenger_carrier = str(passenger).upper() in [
                "Y",
                "YES",
                "TRUE",
            ]

        # Insurance
        dossier.bipd_insurance_on_file = data.get("bipdInsuranceOnFile")
        dossier.bipd_insurance_required = data.get("bipdInsuranceRequired")
        dossier.bipd_required_amount = data.get("bipdRequiredAmount")
        dossier.cargo_insurance_on_file = data.get("cargoInsuranceOnFile")
        dossier.cargo_insurance_required = data.get("cargoInsuranceRequired")
        dossier.bond_insurance_on_file = data.get("bondInsuranceOnFile")
        dossier.bond_insurance_required = data.get("bondInsuranceRequired")

        # Safety
        dossier.safety_rating = data.get("safetyRating")
        dossier.safety_rating_date = data.get("safetyRatingDate")
        dossier.out_of_service_date = data.get("oosDate")
        dossier.mcs150_date = data.get("mcs150Date")
        dossier.mcs150_outdated = data.get("mcs150Outdated")
        dossier.iss_score = str(data.get("issScore")) if data.get("issScore") else None

        try:
            dossier.mcs150_mileage = (
                int(data.get("mcs150Mileage")) if data.get("mcs150Mileage") else None
            )
        except (ValueError, TypeError):
            pass

        # Crash data
        try:
            dossier.crashes_total = int(data.get("crashTotal", 0) or 0)
            dossier.crashes_fatal = int(data.get("fatalCrash", 0) or 0)
            dossier.crashes_injury = int(data.get("injCrash", 0) or 0)
            dossier.crashes_tow = int(data.get("towawayCrash", 0) or 0)
        except (ValueError, TypeError):
            pass

        # Inspection data
        try:
            dossier.inspections_total = (
                int(data.get("driverInsp", 0) or 0)
                + int(data.get("vehicleInsp", 0) or 0)
                + int(data.get("hazmatInsp", 0) or 0)
            )
            dossier.inspections_vehicle_oos_rate = float(
                data.get("vehicleOosRate", 0.0) or 0.0
            )
            dossier.inspections_driver_oos_rate = float(
                data.get("driverOosRate", 0.0) or 0.0
            )
        except (ValueError, TypeError):
            pass

        # National average comparisons
        dossier.driver_oos_rate_national_average = data.get(
            "driverOosRateNationalAverage"
        )
        dossier.vehicle_oos_rate_national_average = data.get(
            "vehicleOosRateNationalAverage"
        )

        # operation_classification mapping
        try:
            carrier_op = data.get("carrierOperation") or {}
            dossier.operation_classification = carrier_op.get("carrierOperationDesc")
        except Exception:
            pass

        if basics:
            dossier.basics = basics

        if cargo:
            cargo_carried = []
            for item in cargo:
                if isinstance(item, dict) and "cargo_classification_desc" in item:
                    cargo_carried.append(str(item["cargo_classification_desc"]))
                elif isinstance(item, str):
                    cargo_carried.append(item)
            dossier.cargo_carried = cargo_carried

        return dossier

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        """Convert a value to float, returning None on failure."""
        if value is None:
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def parse_basics_array(
        self, basics: dict, is_passenger_carrier: bool = False
    ) -> list[BasicScoreItem]:
        """Parse the raw FMCSA basics dict into a list of BasicScoreItem.

        Handles two known response formats from the FMCSA QC API:

        **Format A** (older/cached): flat items with string ``basicsType``,
        ``basicsMeasure``, ``basicsPercentile``, ``basicsNbrInsp``,
        ``basicsNbrViol``, ``basicsExceedIndicator``.

        **Format B** (current live API): each item wraps data under a
        ``basic`` key with nested ``basicsType`` object (has ``basicsCode``
        / ``basicsShortDesc``), ``measureValue``, ``basicsPercentile``
        (may be ``"Not Public"``), ``totalInspectionWithViolation``,
        ``totalViolation``, ``exceededFMCSAInterventionThreshold``.
        """
        if not basics:
            return []

        # Unwrap carrier envelope if present
        data = basics
        if isinstance(data, dict) and "carrier" in data:
            data = data["carrier"]

        # Locate the array
        items: list = []
        if isinstance(data, dict):
            items = data.get("basicsArray") or data.get("basics") or []
        elif isinstance(data, list):
            items = data

        if not items or not isinstance(items, list):
            return []

        result: list[BasicScoreItem] = []
        for raw_item in items:
            if not isinstance(raw_item, dict):
                continue

            # Format B: unwrap "basic" envelope
            item = raw_item.get("basic", raw_item) if "basic" in raw_item else raw_item

            # Extract category name — may be a string or an object
            basics_type = item.get("basicsType") or item.get("basicsCategory") or ""
            if isinstance(basics_type, dict):
                category = (
                    basics_type.get("basicsCode")
                    or basics_type.get("basicsShortDesc")
                    or ""
                )
            else:
                category = str(basics_type)

            if not category:
                continue

            category_key = BASIC_KEY_MAP.get(
                category, category.lower().replace(" ", "_").replace("/", "_")
            )
            thresholds = (
                BASIC_THRESHOLDS_PASSENGER if is_passenger_carrier else BASIC_THRESHOLDS
            )
            threshold = thresholds.get(category, 60 if is_passenger_carrier else 65)

            # --- Exceeds threshold ---
            # Format A: basicsExceedIndicator (bool / "Y" / 1)
            # Format B: exceededFMCSAInterventionThreshold ("1" = yes, "-1" = no)
            exceed_raw = item.get("basicsExceedIndicator")
            if exceed_raw is None:
                exceed_raw = item.get("exceededFMCSAInterventionThreshold")
            if isinstance(exceed_raw, bool):
                exceeds_threshold = exceed_raw
            elif isinstance(exceed_raw, str):
                exceeds_threshold = exceed_raw.upper() in ("Y", "YES", "TRUE", "1")
            elif isinstance(exceed_raw, int):
                exceeds_threshold = exceed_raw == 1
            else:
                exceeds_threshold = False

            # --- Percentile ---
            # Format B may return "Not Public" as a string
            percentile_raw = item.get("basicsPercentile")
            if (
                isinstance(percentile_raw, str)
                and not percentile_raw.replace(".", "", 1).replace("-", "", 1).isdigit()
            ):
                percentile = None  # "Not Public" etc.
            else:
                percentile = self._safe_float(percentile_raw)

            # --- Measure ---
            measure = self._safe_float(
                item.get("basicsMeasure") or item.get("measureValue")
            )

            # --- Inspections / Violations ---
            road_side_inspections_raw = item.get("basicsNbrInsp") or item.get(
                "totalInspectionWithViolation"
            )
            road_side_violations_raw = item.get("basicsNbrViol") or item.get(
                "totalViolation"
            )

            road_side_inspections: int | None = None
            if road_side_inspections_raw is not None:
                try:
                    road_side_inspections = int(road_side_inspections_raw)
                except (ValueError, TypeError):
                    pass

            road_side_violations: int | None = None
            if road_side_violations_raw is not None:
                try:
                    road_side_violations = int(road_side_violations_raw)
                except (ValueError, TypeError):
                    pass

            # --- Threshold override from API ---
            api_threshold = item.get("basicsViolationThreshold")
            if api_threshold is not None:
                try:
                    threshold = int(api_threshold)
                except (ValueError, TypeError):
                    pass

            result.append(
                BasicScoreItem(
                    category=category,
                    category_key=category_key,
                    measure=measure,
                    percentile=percentile,
                    exceeds_threshold=exceeds_threshold,
                    threshold=threshold,
                    road_side_inspections=road_side_inspections,
                    road_side_violations=road_side_violations,
                )
            )

        return result


fmcsa_service_instance = FMCSAService()


# _fmcsa_service_instance: FMCSAService | None = None
# def get_fmcsa_service() -> FMCSAService:
#     global _fmcsa_service_instance
#     if _fmcsa_service_instance is None:
#         _fmcsa_service_instance = FMCSAService()
#     return _fmcsa_service_instance
