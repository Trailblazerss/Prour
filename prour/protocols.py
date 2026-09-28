"""Cross-phase protocol version stamps for artifact compatibility checks."""

ACTION_SPACE_PROTOCOL = "structured_tool_arguments_v2"

# Router semantics version. Bump whenever the runtime routing/eligibility rules
# change in a way that could invalidate fixed thresholds or mode-labeled data.
ROUTER_PROTOCOL = "router_structured_response_gate_v2"
