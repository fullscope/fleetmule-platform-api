import time
from typing import Any, Optional

import httpx
import structlog

from src.schemas.research import CarrierDossier
from src.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


class SimpleCache:
    def __init__(self, ttl_seconds: int = 3600):
        self.cache: dict[str, tuple[Any, float]] = {}
        self.ttl = ttl_seconds

    def get(self, key: str) -> Optional[Any]:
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

    async def _request(self, path: str) -> Optional[Any]:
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
            logger.error(f"FMCSA API Error on {path}: {str(e)}")
            return None

    async def get_carrier_by_dot(self, dot_number: str) -> CarrierDossier:
        data = await self._request(f"carriers/{dot_number}")

        # Fetch enrichment data
        basics = await self.get_carrier_basics(dot_number)
        inspections = await self.get_carrier_inspections(dot_number)
        crashes = await self.get_carrier_crashes(dot_number)
        cargo = await self.get_carrier_cargo(dot_number)

        return self._parse_dossier(
            data,
            dot_number=dot_number,
            basics=basics,
            inspections=inspections,
            crashes=crashes,
            cargo=cargo,
        )

    async def get_carrier_by_mc(self, mc_number: str) -> CarrierDossier:
        # Sometimes FMCSA requires docket-number/{mc_number}
        data = await self._request(f"carriers/docket-number/{mc_number}")

        # We need dot_number to fetch enrichment data, which may be in the data payload
        dot_number = None
        if data:
            carrier_data = data.get("carrier", data) if isinstance(data, dict) else data
            if isinstance(carrier_data, dict):
                dot_number = str(carrier_data.get("dotNumber", ""))

        basics, inspections, crashes, cargo = {}, [], [], []
        if dot_number:
            basics = await self.get_carrier_basics(dot_number)
            inspections = await self.get_carrier_inspections(dot_number)
            crashes = await self.get_carrier_crashes(dot_number)
            cargo = await self.get_carrier_cargo(dot_number)

        return self._parse_dossier(
            data,
            mc_number=mc_number,
            dot_number=dot_number if dot_number else None,
            basics=basics,
            inspections=inspections,
            crashes=crashes,
            cargo=cargo,
        )

    async def get_carrier_basics(self, dot_number: str) -> dict:
        data = await self._request(f"carriers/{dot_number}/basics")
        if isinstance(data, dict):
            return data
        elif isinstance(data, list) and len(data) > 0:
            return data[0] if isinstance(data[0], dict) else {"basics": data}
        return {}

    async def get_carrier_inspections(self, dot_number: str) -> list[dict]:
        data = await self._request(f"carriers/{dot_number}/inspections")
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "inspections" in data:
            return data["inspections"]
        return []

    async def get_carrier_crashes(self, dot_number: str) -> list[dict]:
        data = await self._request(f"carriers/{dot_number}/crashes")
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "crashes" in data:
            return data["crashes"]
        return []

    async def get_carrier_cargo(self, dot_number: str) -> list[dict]:
        data = await self._request(f"carriers/{dot_number}/cargo-carried")
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "cargo" in data:
            return data["cargo"]
        return []

    def _parse_dossier(
        self,
        data: Optional[dict],
        dot_number: Optional[str] = None,
        mc_number: Optional[str] = None,
        basics: Optional[dict] = None,
        inspections: Optional[list] = None,
        crashes: Optional[list] = None,
        cargo: Optional[list] = None,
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
        dossier.legal_name = data.get("legalName")
        dossier.dba_name = data.get("dbaName")

        # Determine authority status. Could be in 'allowedToOperate'
        allowed = data.get("allowedToOperate")
        if allowed is not None:
            dossier.authority_status = (
                "active" if str(allowed).upper() in ["Y", "YES", "TRUE"] else "inactive"
            )

        dossier.safety_rating = data.get("safetyRating")
        dossier.safety_rating_date = data.get("ratingDate")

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
        dossier.phone = data.get("telephone")

        # If there's out of service date
        dossier.out_of_service_date = data.get("oosDate")
        dossier.mcs150_date = data.get("mcs150Date")

        try:
            dossier.mcs150_mileage = (
                int(data.get("mcs150Mileage")) if data.get("mcs150Mileage") else None
            )
        except (ValueError, TypeError):
            pass

        # We don't have crash and inspection records directly in root usually, but if we do:
        try:
            dossier.inspections_total = (
                int(data.get("totalInspections", 0))
                if data.get("totalInspections")
                else None
            )
            dossier.crashes_total = (
                int(data.get("totalCrashes", 0)) if data.get("totalCrashes") else None
            )
        except (ValueError, TypeError):
            pass

        # operation_classification mapping
        try:
            op_class = data.get("operationClassification") if data else None
            # Extract classification name if it's a structural field
            if isinstance(op_class, str):
                dossier.operation_classification = op_class
        except Exception:
            pass

        if basics:
            dossier.basics = basics

        if inspections:
            dossier.inspections_total = len(inspections)
            # Calculate OOS rates from inspection data
            vehicle_oos = 0
            driver_oos = 0
            total_vehicle = 0
            total_driver = 0
            for i in inspections:
                try:
                    insp_level_id = int(i.get("insp_level_id"))
                except (ValueError, TypeError):
                    insp_level_id = -1

                if insp_level_id in [1, 2, 5]:  # Vehicle
                    total_vehicle += 1
                    if (
                        i.get("vehicle_oos_total")
                        and int(i.get("vehicle_oos_total", 0)) > 0
                    ):
                        vehicle_oos += 1
                if insp_level_id in [1, 2, 3]:  # Driver
                    total_driver += 1
                    if (
                        i.get("driver_oos_total")
                        and int(i.get("driver_oos_total", 0)) > 0
                    ):
                        driver_oos += 1

            if total_vehicle > 0:
                dossier.inspections_vehicle_oos_rate = round(
                    (vehicle_oos / total_vehicle) * 100, 2
                )
            if total_driver > 0:
                dossier.inspections_driver_oos_rate = round(
                    (driver_oos / total_driver) * 100, 2
                )

            if "totalInspections" not in data and "inspections_total" not in data:
                dossier.inspections_total = len(inspections)

        if crashes:
            dossier.crashes_total = len(crashes)
            crashes_fatal = 0
            crashes_injury = 0
            crashes_tow = 0

            for crash in crashes:
                crashes_fatal += int(crash.get("fatalities", 0) or 0)
                crashes_injury += int(crash.get("injuries", 0) or 0)
                if crash.get("tow_away") == "Y":
                    crashes_tow += 1

            dossier.crashes_fatal = crashes_fatal
            dossier.crashes_injury = crashes_injury
            dossier.crashes_tow = crashes_tow

        if cargo:
            cargo_carried = []
            for item in cargo:
                if isinstance(item, dict) and "cargo_classification_desc" in item:
                    cargo_carried.append(str(item["cargo_classification_desc"]))
                elif isinstance(item, str):
                    cargo_carried.append(item)
            dossier.cargo_carried = cargo_carried

        return dossier


fmcsa_service_instance = FMCSAService()


# _fmcsa_service_instance: FMCSAService | None = None
# def get_fmcsa_service() -> FMCSAService:
#     global _fmcsa_service_instance
#     if _fmcsa_service_instance is None:
#         _fmcsa_service_instance = FMCSAService()
#     return _fmcsa_service_instance
