"""Eligibility guards shared by grading, reporting and saved-patch replay."""


def require_strict_evidence(value):
    """Reject exploratory evidence even when moved into an ordinary results folder."""
    if isinstance(value, dict):
        if (value.get('artifact_kind') == 'exploratory_certificate_control'
                or value.get('certificate_time_policy') == 'ignore_validity_period'
                or value.get('health_gate_eligible') is False
                or value.get('promotion_eligible') is False):
            raise ValueError('Exploratory or restricted diagnostic evidence is ineligible for strict grading and promotion')
        for child in value.values():
            require_strict_evidence(child)
    elif isinstance(value, list):
        for child in value:
            require_strict_evidence(child)
