"""Domain constants, attack taxonomy, label mappings, and UI theme palette."""

from typing import Dict, List

APP_TITLE = "IoT Sentinel AI"
APP_SUBTITLE = "Intelligent IoT Network Intrusion Detection & Security Monitoring"
APP_VERSION = "1.0.0"

# Canonical 8-class target taxonomy (7 attack categories + Benign)
ATTACK_CATEGORIES: List[str] = [
    "Benign",
    "DoS",
    "DDoS",
    "Reconnaissance",
    "Web-based",
    "Brute Force",
    "Spoofing",
    "Mirai",
]

MALICIOUS_CATEGORIES: List[str] = [c for c in ATTACK_CATEGORIES if c != "Benign"]

# Explicit, documented mapping from raw CICIoT2023 dataset labels to canonical categories.
# Covers all 34 official CICIoT2023 labels (33 attacks + BenignTraffic).
CICIOT2023_LABEL_MAP: Dict[str, str] = {
    # Benign
    "BenignTraffic": "Benign",
    "Benign": "Benign",
    "BENIGN": "Benign",
    # DDoS (12 variants)
    "DDoS-ICMP_Flood": "DDoS",
    "DDoS-UDP_Flood": "DDoS",
    "DDoS-TCP_Flood": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS",
    "DDoS-SYN_Flood": "DDoS",
    "DDoS-RSTFINFlood": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS",
    "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS",
    "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-HTTP_Flood": "DDoS",
    "DDoS-SlowLoris": "DDoS",
    # DoS (4 variants)
    "DoS-UDP_Flood": "DoS",
    "DoS-TCP_Flood": "DoS",
    "DoS-SYN_Flood": "DoS",
    "DoS-HTTP_Flood": "DoS",
    # Reconnaissance (5 variants)
    "Recon-HostDiscovery": "Reconnaissance",
    "Recon-OSScan": "Reconnaissance",
    "Recon-PortScan": "Reconnaissance",
    "Recon-PingSweep": "Reconnaissance",
    "VulnerabilityScan": "Reconnaissance",
    # Web-based attacks (6 variants)
    "SqlInjection": "Web-based",
    "CommandInjection": "Web-based",
    "XSS": "Web-based",
    "Uploading_Attack": "Web-based",
    "BrowserHijacking": "Web-based",
    "Backdoor_Malware": "Web-based",
    # Brute Force (1 variant)
    "DictionaryBruteForce": "Brute Force",
    # Spoofing / Impersonation (2 variants)
    "MITM-ArpSpoofing": "Spoofing",
    "DNS_Spoofing": "Spoofing",
    # Mirai Botnet (3 variants)
    "Mirai-greeth_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    "Mirai-greip_flood": "Mirai",
}

# Incident investigation lifecycle states
INCIDENT_STATUSES: List[str] = [
    "New",
    "Acknowledged",
    "Investigating",
    "Confirmed",
    "False Positive",
    "Resolved",
]

# Severity levels ordered from highest to lowest
SEVERITY_LEVELS: List[str] = ["Critical", "High", "Medium", "Low", "Info"]

# Device risk states
DEVICE_RISK_STATES: List[str] = [
    "Normal",
    "Warning",
    "High Risk",
    "Quarantined (Simulated)",
]

# Base severity prior per attack category
CATEGORY_BASE_SEVERITY: Dict[str, str] = {
    "Benign": "Info",
    "Reconnaissance": "Medium",
    "Brute Force": "High",
    "Spoofing": "High",
    "Web-based": "High",
    "DoS": "Critical",
    "DDoS": "Critical",
    "Mirai": "Critical",
}

# Light-mode Frosted Glass + Signal Lime + Ink + Slate + Mist + White theme tokens
THEME_COLORS: Dict[str, str] = {
    "bg_primary": "#F6F7F9",       # White / soft Mist ground
    "bg_secondary": "#ECEFF3",     # Mist support surface
    "bg_card": "rgba(255, 255, 255, 0.72)",  # Frosted light glass card
    "border": "rgba(13, 15, 18, 0.09)",
    "text_primary": "#0D0F12",     # Ink primary text
    "text_secondary": "#5E6875",   # Slate support text
    "text_mist": "#3A424D",        # Deep slate secondary text
    "accent_lime": "#D9FA2E",      # Signal Lime primary block
    "accent_blue": "#2563EB",
    "accent_cyan": "#0891B2",
    "green": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
}

SEVERITY_COLORS: Dict[str, str] = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Medium": "#F59E0B",
    "Low": "#3B82F6",
    "Info": "#10B981",
}

CATEGORY_COLORS: Dict[str, str] = {
    "Benign": "#10B981",
    "Unclassified Anomaly": "#64748B",
    "DoS": "#EF4444",
    "DDoS": "#DC2626",
    "Reconnaissance": "#06B6D4",
    "Web-based": "#8B5CF6",
    "Brute Force": "#F59E0B",
    "Spoofing": "#EC4899",
    "Mirai": "#F97316",
}
