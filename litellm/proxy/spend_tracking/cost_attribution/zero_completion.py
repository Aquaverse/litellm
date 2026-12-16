"""Per-attempt zero completion insurance eligibility and settlement calculator."""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict

from litellm.proxy.spend_tracking.budget_quarantine.models import DeploymentBillingEdition
from litellm.proxy.spend_tracking.cost_attribution.models import (
    AttemptTerminationKind,
    CredentialFundingSource,
    SettlementAccountingStatus,
)

_ELIGIBLE_WAIVER_TERMINATIONS: Final[frozenset[AttemptTerminationKind]] = frozenset(
    {
        AttemptTerminationKind.EMPTY_COMPLETION,
        AttemptTerminationKind.UPSTREAM_ERROR,
    }
)


class ZeroCompletionDecision(BaseModel):
    """Deterministic settlement breakdown for one business attempt."""

    model_config = ConfigDict(frozen=True)

    waived: bool
    reason_code: str
    accounting_status: SettlementAccountingStatus
    confirmed_customer_model_payable_nanos: int
    confirmed_customer_auxiliary_payable_nanos: int
    confirmed_customer_total_payable_nanos: int
    platform_zero_completion_absorbed_nanos: int
    byok_external_vendor_estimate_nanos: int


def _saas_disqualification_reason(
    *,
    completion_tokens: int,
    reasoning_tokens: int,
    has_usable_tool_call: bool,
    has_usable_media_output: bool,
    is_refusal: bool,
    termination_kind: AttemptTerminationKind,
) -> str | None:
    if is_refusal or termination_kind == AttemptTerminationKind.REFUSAL_COMPLETION:
        return "normal_refusal_billable"
    if reasoning_tokens > 0:
        return "reasoning_tokens_consumed_billable"
    if completion_tokens > 0:
        return "output_tokens_consumed_billable"
    if has_usable_tool_call:
        return "usable_tool_call_present_billable"
    if has_usable_media_output:
        return "usable_media_output_present_billable"
    if termination_kind not in _ELIGIBLE_WAIVER_TERMINATIONS:
        return "termination_not_zero_completion_eligible"
    return None


def evaluate_zero_completion_settlement(
    *,
    edition: DeploymentBillingEdition,
    credential_source: CredentialFundingSource,
    completion_tokens: int,
    reasoning_tokens: int,
    has_usable_tool_call: bool,
    has_usable_media_output: bool,
    is_refusal: bool,
    termination_kind: AttemptTerminationKind,
    input_model_cost_nanos: int,
    output_model_cost_nanos: int,
    auxiliary_service_cost_nanos: int,
) -> ZeroCompletionDecision:
    """Evaluate per-attempt customer charge vs zero-output model fee waiver and platform absorption."""
    actual_model_cost_nanos: Final[int] = input_model_cost_nanos + output_model_cost_nanos
    if (
        edition == DeploymentBillingEdition.ON_PREM_LICENSE
        or credential_source == CredentialFundingSource.ON_PREM_CUSTOMER
    ):
        return ZeroCompletionDecision(
            waived=False,
            reason_code="on_prem_license_exempt",
            accounting_status=SettlementAccountingStatus.SETTLED_ON_PREM_LICENSE,
            confirmed_customer_model_payable_nanos=0,
            confirmed_customer_auxiliary_payable_nanos=0,
            confirmed_customer_total_payable_nanos=0,
            platform_zero_completion_absorbed_nanos=0,
            byok_external_vendor_estimate_nanos=actual_model_cost_nanos + auxiliary_service_cost_nanos,
        )

    if credential_source == CredentialFundingSource.CUSTOMER_BYOK:
        return ZeroCompletionDecision(
            waived=False,
            reason_code="byok_external_vendor_billed",
            accounting_status=SettlementAccountingStatus.SETTLED_BYOK_EXTERNAL,
            confirmed_customer_model_payable_nanos=0,
            confirmed_customer_auxiliary_payable_nanos=auxiliary_service_cost_nanos,
            confirmed_customer_total_payable_nanos=auxiliary_service_cost_nanos,
            platform_zero_completion_absorbed_nanos=0,
            byok_external_vendor_estimate_nanos=actual_model_cost_nanos,
        )

    disqualifier: Final[str | None] = _saas_disqualification_reason(
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        has_usable_tool_call=has_usable_tool_call,
        has_usable_media_output=has_usable_media_output,
        is_refusal=is_refusal,
        termination_kind=termination_kind,
    )
    if disqualifier is not None:
        return ZeroCompletionDecision(
            waived=False,
            reason_code=disqualifier,
            accounting_status=SettlementAccountingStatus.SETTLED_CHARGED,
            confirmed_customer_model_payable_nanos=actual_model_cost_nanos,
            confirmed_customer_auxiliary_payable_nanos=auxiliary_service_cost_nanos,
            confirmed_customer_total_payable_nanos=actual_model_cost_nanos + auxiliary_service_cost_nanos,
            platform_zero_completion_absorbed_nanos=0,
            byok_external_vendor_estimate_nanos=actual_model_cost_nanos,
        )

    waiver_reason: Final[str] = (
        "zero_completion_waived_empty_termination"
        if termination_kind == AttemptTerminationKind.EMPTY_COMPLETION
        else "zero_completion_waived_error_termination"
    )
    return ZeroCompletionDecision(
        waived=True,
        reason_code=waiver_reason,
        accounting_status=SettlementAccountingStatus.SETTLED_ZERO_COMPLETION_WAIVED,
        confirmed_customer_model_payable_nanos=0,
        confirmed_customer_auxiliary_payable_nanos=auxiliary_service_cost_nanos,
        confirmed_customer_total_payable_nanos=auxiliary_service_cost_nanos,
        platform_zero_completion_absorbed_nanos=actual_model_cost_nanos,
        byok_external_vendor_estimate_nanos=actual_model_cost_nanos,
    )
