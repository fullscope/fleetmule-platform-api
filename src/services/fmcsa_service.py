import time
from typing import Any, Optional
from urllib.parse import quote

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
            logger.error("FMCSA API error", path=path, error=str(e))
            raise

    async def get_carrier_by_dot(self, dot_number: str) -> CarrierDossier:
        data = await self._request(f"carriers/{dot_number}")

        # API may return a list of carriers; unwrap to first element
        if isinstance(data, list):
            data = data[0] if data else None

        # Fetch enrichment data
        basics = await self.get_carrier_basics(dot_number)
        cargo = await self.get_carrier_cargo(dot_number)

        return self._parse_dossier(
            data,
            dot_number=dot_number,
            basics=basics,
            cargo=cargo,
        )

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

        return self._parse_dossier(
            data,
            mc_number=mc_number,
            dot_number=dot_number if dot_number else None,
            basics=basics,
            cargo=cargo,
        )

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
        return results

    async def get_carrier_basics(self, dot_number: str) -> dict:
        data = await self._request(f"carriers/{dot_number}/basics")
        if isinstance(data, dict):
            return data
        elif isinstance(data, list) and len(data) > 0:
            return data[0] if isinstance(data[0], dict) else {"basics": data}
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
        data: Optional[dict],
        dot_number: Optional[str] = None,
        mc_number: Optional[str] = None,
        basics: Optional[dict] = None,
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


fmcsa_service_instance = FMCSAService()


# _fmcsa_service_instance: FMCSAService | None = None
# def get_fmcsa_service() -> FMCSAService:
#     global _fmcsa_service_instance
#     if _fmcsa_service_instance is None:
#         _fmcsa_service_instance = FMCSAService()
#     return _fmcsa_service_instance
