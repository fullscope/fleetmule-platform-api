from .application import (
    ApplicationSignature,
)
from .candidate import (
    CandidateActivity,
    CandidateChecklist,
    HiringFlag,
)
from .client import (
    Activity,
    Alert,
    AlertCategory,
    AlertSeverity,
    AlertStatus,
    Client,
    UserClientMembership,
)
from .document import (
    EntityDocument,
    EntityDocumentFile,
)
from .driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    Vehicle,
    VehicleAssignment,
)
from .driver_application import (
    Accident,
    AddressHistory,
    DriverApplication,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from .enums import CIEnum
from .esign import (
    EsignAgreement,
    EsignArtifact,
    EsignEvent,
    EsignSigner,
    EsignTemplate,
)
from .fleet_maintenance import (
    DVIRDefect,
    DVIRDefectCategory,
    DVIRDefectSeverity,
    DVIRDefectStatus,
    DVIRInspectionType,
    DVIRItem,
    DVIRItemStatus,
    DVIROverallCondition,
    DVIRReport,
    DVIRStatus,
    MaintenanceAlert,
    MaintenanceAlertSeverity,
    MaintenanceAlertType,
    MaintenanceRecord,
    MaintenanceServiceType,
    OdometerEvent,
    OdometerSource,
    PMSchedule,
    PMScheduleStatus,
    ServiceCategory,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
    WorkOrderStatusEvent,
)
from .fmcsa import (
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)
from .notification import (
    NotificationPriority,
    NotificationType,
    UserNotification,
)
from .rbac import (
    PERMISSION_CATEGORIES,
    PERMISSIONS,
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from .task import Task, TaskPriority, TaskStatus
from .user import User, UserRole

__all__ = [
    # Enums (base)
    "CIEnum",
    # User / Auth
    "User",
    "UserRole",
    # Client / Core
    "Client",
    "UserClientMembership",
    "Activity",
    "Alert",
    "AlertCategory",
    "AlertSeverity",
    "AlertStatus",
    # Driver
    "Driver",
    "Vehicle",
    "VehicleAssignment",
    "AssignmentRole",
    "AssignmentStatus",
    # Hiring / Candidate
    "CandidateChecklist",
    "CandidateActivity",
    "HiringFlag",
    # Application
    "ApplicationSignature",
    "DriverApplication",
    "EmploymentHistory",
    "AddressHistory",
    "Violation",
    "Accident",
    "UnemploymentPeriod",
    # Documents
    "EntityDocument",
    "EntityDocumentFile",
    # Fleet Maintenance
    "OdometerEvent",
    "OdometerSource",
    "MaintenanceServiceType",
    "ServiceCategory",
    "PMSchedule",
    "PMScheduleStatus",
    "MaintenanceRecord",
    "WorkOrder",
    "WorkOrderStatus",
    "WorkOrderPriority",
    "WorkOrderSource",
    "WorkOrderStatusEvent",
    "MaintenanceAlert",
    "MaintenanceAlertType",
    "MaintenanceAlertSeverity",
    "DVIRReport",
    "DVIRInspectionType",
    "DVIROverallCondition",
    "DVIRStatus",
    "DVIRItem",
    "DVIRItemStatus",
    "DVIRDefect",
    "DVIRDefectCategory",
    "DVIRDefectSeverity",
    "DVIRDefectStatus",
    # eSign
    "EsignTemplate",
    "EsignAgreement",
    "EsignSigner",
    "EsignEvent",
    "EsignArtifact",
    # Notifications
    "UserNotification",
    "NotificationType",
    "NotificationPriority",
    # RBAC
    "Permission",
    "Role",
    "RolePermission",
    "UserRoleAssignment",
    "PERMISSIONS",
    "PERMISSION_CATEGORIES",
    # Tasks
    "Task",
    "TaskPriority",
    "TaskStatus",
    # FMCSA
    "FmcsaInspection",
    "FmcsaViolation",
    "FmcsaCrash",
    "FmcsaSyncLog",
    "ViolationType",
    "FmcsaDataType",
    "FmcsaSyncStatus",
]
