from src.schemas.driver_application import (
    AddressUpdate,
    ConsentsUpdate,
    DrivingSchoolUpdate,
    EducationUpdate,
    FmcsrUpdate,
    LegalUpdate,
    LicenseUpdate,
    MedicalUpdate,
    MilitaryUpdate,
    PersonalInfoUpdate,
    PreviousOrientationUpdate,
)


class UpdateDetailsModel(
    PersonalInfoUpdate,
    AddressUpdate,
    LicenseUpdate,
    MedicalUpdate,
    FmcsrUpdate,
    LegalUpdate,
    ConsentsUpdate,
    MilitaryUpdate,
    EducationUpdate,
    DrivingSchoolUpdate,
    PreviousOrientationUpdate,
):
    pass
