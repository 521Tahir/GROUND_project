Exported by the paper authors' script from scripts/vnext/v4_prompts.py, the runner templates (oc_v4_*.py),
GROUND_V4/cegtr/cegtr.py and GROUND_V4/benchmarks_v4/annotation/instructions.md. Strings are verbatim; only line breaks
were inserted for display (60 columns). Angle-bracket placeholders stand for per-item content.

Definition rendering for renamed scene concepts. When a scene concept is defined by a natural-language rule that does not contain its
name (e.g. "A sports scene is supervised if sports equipment is present and a person is present.") and the question uses another name,
the rule is preceded by: In this task, an image shows "<NAME>" exactly when the following holds.
