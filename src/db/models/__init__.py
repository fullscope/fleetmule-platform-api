from .application import (
    ApplicationSignature,
)
from .bot_allowed_dm import BotAllowedDM
from .bot_allowed_group import BotAllowedGroup
from .candidate import (
    CandidateActivity,
    CandidateChecklist,
    HiringFlag,
)
from .chat import ChatConversation, ChatMessage
from .client import (
    Activity,
    Alert,
    AlertCategory,
    AlertSeverity,
    AlertStatus,
    Client,
    UserClientMembership,
)
from .credential import (
    ClientCredential,
    CredentialStatus,
)
from .document import (
    EntityDocument,
    EntityDocumentFile,
)
from .document_template import (
    DocumentTemplate,
    DocumentTemplateCategory,
    DocumentTemplateStatus,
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
    DrivingExperience,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from .enums import CIEnum
from .esign import (
    EsignAgreement,
    EsignArtifact,
    EsignEvent,
    EsignPackage,
    EsignPackageStatus,
    EsignSigner,
    EsignTemplate,
    EsignTemplatePackage,
    EsignTemplatePackageItem,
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
    FmcsaCarrierProfile,
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaInsurance,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)
from .insurance_contact import CoverageType, InsuranceContact
from .notification import (
    NotificationPriority,
    NotificationType,
    UserNotification,
)
from .pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
)
from .rbac import (
    PERMISSION_CATEGORIES,
    PERMISSIONS,
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from .scheduled_task import (
    DeliveryChannel,
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    TriggeredBy,
)
from .task import Task, TaskPriority, TaskStatus
from .user import User, UserRole
from .user_chat_preference import UserChatPreference

# UnifiedChat models (pluggable inbox module)
from src.unifiedchat.models import (
    ChannelEmail,
    ChannelTelegram,
    ChannelTwilioSms,
    ChannelVoice,
    ContentType,
    ConversationStatus,
    UcAutomationRule,
    UcContact,
    UcContactInbox,
    UcConversation,
    UcConversationParticipant,
    UcInbox,
    UcInboxMember,
    UcMessage,
    MessageStatus,
    MessageType,
)

__all__ = [
    # Enums (base)
    "CIEnum",
    # Chat
    "ChatConversation",
    "ChatMessage",
    # User Chat Preference
    "UserChatPreference",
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
    "DrivingExperience",
    # Documents
    "EntityDocument",
    "EntityDocumentFile",
    # Document Templates
    "DocumentTemplate",
    "DocumentTemplateCategory",
    "DocumentTemplateStatus",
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
    "EsignPackage",
    "EsignPackageStatus",
    "EsignAgreement",
    "EsignSigner",
    "EsignEvent",
    "EsignArtifact",
    "EsignTemplatePackage",
    "EsignTemplatePackageItem",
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
    # Credentials
    "ClientCredential",
    "CredentialStatus",
    # Scheduled Tasks
    "ScheduledTask",
    "ScheduledTaskRun",
    "ScheduledTaskType",
    "ScheduledTaskStatus",
    "DeliveryChannel",
    "RunStatus",
    "TriggeredBy",
    # Tasks
    "Task",
    "TaskPriority",
    "TaskStatus",
    # Insurance Contacts
    "InsuranceContact",
    "CoverageType",
    # Bot
    "BotAllowedDM",
    "BotAllowedGroup",
    # FMCSA
    "FmcsaInspection",
    "FmcsaViolation",
    "FmcsaCrash",
    "FmcsaCarrierProfile",
    "FmcsaInsurance",
    "FmcsaSyncLog",
    "ViolationType",
    "FmcsaDataType",
    "FmcsaSyncStatus",
    # PEV
    "PevRequest",
    "PevAttempt",
    "PevRequestStatus",
    "PevAttemptMethod",
    # UnifiedChat
    "UcInbox",
    "UcInboxMember",
    "UcContact",
    "UcContactInbox",
    "UcConversation",
    "ConversationStatus",
    "UcMessage",
    "ContentType",
    "MessageStatus",
    "MessageType",
    "UcAutomationRule",
    "ChannelTelegram",
    "ChannelEmail",
    "ChannelVoice",
    "ChannelTwilioSms",
    "UcConversationParticipant",
]
