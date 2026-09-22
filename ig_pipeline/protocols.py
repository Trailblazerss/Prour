"""Cross-phase protocol version stamps for artifact compatibility checks."""

ACTION_SPACE_PROTOCOL = "tool_plus_respond_v1"

# Router semantics version. Bump whenever the runtime routing/eligibility rules
# change in a way that could invalidate calibrated thresholds or mode-labeled
# training artifacts.
ROUTER_PROTOCOL = "router_response_gate_v1"
