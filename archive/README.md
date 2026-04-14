# Archive

## iteration_log_pre_style_rewrite.md

Evaluation runs from before style rewriting was implemented. During these runs,
`styled_response` was set directly equal to `raw_response` in `graph/nodes.py`
(no LLM rewrite step). All style scores (~0.66) reflect the raw RAG generator
output measured against Allen's style profile — not a styled response.

These entries are preserved as a reference baseline for the no-rewrite condition,
but are not valid tuning iterations. The live iteration log begins after the style
rewriter was implemented.
