def classify_query(query: str) -> str:
    """Classify queries into broad domain categories using keyword rules."""

    text = query.lower()

    categories = {
        "authentication": (
            "login", "password", "otp", "authentication", "mfa", "sso", "lockout", "keygate"
        ),
        "troubleshooting": (
            "error", "failed", "failure", "troubleshoot", "fix", "issue", "not working", "timeout", "429", "500"
        ),
        "policies": (
            "policy", "compliance", "approval", "retention", "classification", "disaster recovery", "remote work", "privacy"
        ),
        "product_docs": (
            "api", "webhook", "gateway", "integration", "dashboard", "sdk", "architecture", "configuration"
        ),
        "payments": (
            "payment", "transaction", "upi", "charged", "invoice", "expense", "procurement"
        ),
        "refunds": (
            "refund", "reimbursement", "money back", "reversal"
        ),
        "shipping": (
            "shipping", "delivery", "tracking", "shipment", "carrier"
        ),
        "escalation": (
            "escalate", "escalation", "support team", "sla", "ticket"
        ),
    }

    for category, keywords in categories.items():
        if any(keyword in text for keyword in keywords):
            return category

    return "general"