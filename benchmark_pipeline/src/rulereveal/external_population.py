"""Shared vocabulary for the two out-of-library external populations
(deployed algorithms, LLM model-prompt agents).

The core agent_registry.csv split field remains exactly {"reference",
"calibration", "test"} (rulereveal.schemas.AGENT_REGISTRY_SPLITS) --
population_type is a SEPARATE, REQUIRED field on each population's own
registry (deployed_algorithm_registry.csv, the model-prompt registry) and
in combined paper-result tables, never a new split value and never
inferred from an agent ID, filename, or family field.

If external rows are ever merged into a common master registry table for
reporting, they must be assigned split="test" (the only split an out-of-
library population may occupy, for the primary out-of-library analysis)
while population_type is always preserved distinctly -- never collapsed
into "test" alone.
"""

from __future__ import annotations

POPULATION_TYPE_DEPLOYED_ALGORITHM = "deployed_algorithm"
POPULATION_TYPE_LLM = "llm"
EXTERNAL_POPULATION_TYPES = (POPULATION_TYPE_DEPLOYED_ALGORITHM, POPULATION_TYPE_LLM)
MASTER_REGISTRY_SPLIT_FOR_EXTERNAL_POPULATIONS = "test"


def merged_master_registry_row(agent_id: str, domain: str, population_type: str, **extra_fields) -> dict:
    """Build one row for a hypothetical merged master registry table:
    always split="test", population_type required and preserved verbatim
    (never inferred, never defaulted, never omitted). Raises ValueError
    if population_type is not one of the two recognized external
    population types.
    """
    if population_type not in EXTERNAL_POPULATION_TYPES:
        raise ValueError(f"population_type must be one of {EXTERNAL_POPULATION_TYPES}, got {population_type!r}")
    return {
        "agent_id": agent_id,
        "domain": domain,
        "split": MASTER_REGISTRY_SPLIT_FOR_EXTERNAL_POPULATIONS,
        "population_type": population_type,
        **extra_fields,
    }
