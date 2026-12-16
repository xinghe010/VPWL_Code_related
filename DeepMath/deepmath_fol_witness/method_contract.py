"""Machine-readable contract for the released LPWL execution subset.

This module is deliberately dependency-free. The released relation builder,
neural model, experiment scripts, and paper-table builder import or validate
this contract. The manuscript-level serialized trace and independent replayer
remain outside the anonymous partial source appendix.
"""

import argparse
import json
import os
import os.path as osp


REL_EXACT = 0
REL_SAME_PRED = 1
REL_SAME_FUNC = 2
REL_UNIFIABLE = 3
REL_COMPLEMENT = 4
REL_SAME_SCOPE = 5
REL_EQUALITY_REWRITE = 6

RELATION_SPECS = (
    {
        "id": REL_EXACT,
        "name": "exact_match",
        "family": "similarity",
        "execution": "exact_join_tensor",
        "weight": 1.0,
        "claim": "deterministic structural equality cue",
    },
    {
        "id": REL_SAME_PRED,
        "name": "same_predicate",
        "family": "similarity",
        "execution": "exact_join_tensor",
        "weight": 0.8,
        "claim": "same literal-head symbol and arity",
    },
    {
        "id": REL_SAME_FUNC,
        "name": "same_functor",
        "family": "similarity",
        "execution": "exact_join_tensor",
        "weight": 0.7,
        "claim": "same non-literal functor symbol and arity",
    },
    {
        "id": REL_UNIFIABLE,
        "name": "unifiable",
        "family": "strict_witness",
        "execution": "explicit_endpoint_mlp",
        "weight": 1.0,
        "claim": "Robinson-unifiable term pair with occurs-check",
    },
    {
        "id": REL_COMPLEMENT,
        "name": "complementary_literal",
        "family": "strict_witness",
        "execution": "explicit_endpoint_mlp",
        "weight": 1.25,
        "claim": "opposite-polarity literal heads with unifiable atoms",
    },
    {
        "id": REL_SAME_SCOPE,
        "name": "same_scope",
        "family": "similarity",
        "execution": "exact_join_tensor",
        "weight": 0.25,
        "claim": "equal structural scope key; not a proof rule",
    },
    {
        "id": REL_EQUALITY_REWRITE,
        "name": "equality_rewrite",
        "family": "strict_witness",
        "execution": "explicit_endpoint_mlp",
        "weight": 1.1,
        "claim": "potential equality-side/target rewrite location",
    },
)

REL_NAMES = tuple(spec["name"] for spec in RELATION_SPECS)
RELATION_WEIGHTS = {
    int(spec["id"]): float(spec["weight"]) for spec in RELATION_SPECS
}
SIM_RELATIONS = tuple(
    int(spec["id"])
    for spec in RELATION_SPECS
    if spec["family"] == "similarity"
)
STRICT_RELATIONS = tuple(
    int(spec["id"])
    for spec in RELATION_SPECS
    if spec["family"] == "strict_witness"
)
SIM_RELATION_SET = frozenset(SIM_RELATIONS)
STRICT_RELATION_SET = frozenset(STRICT_RELATIONS)


CANONICAL_PIPELINE = (
    "direct_fol_formula_parsing",
    "typed_formula_graph_encoder",
    "strict_and_similarity_cross_graph_relations",
    "bidirectional_hybrid_message_passing",
    "exact_join_tensor_for_similarity_relations",
    "relation_channel_attention",
    "literal_and_global_pooling",
    "task_specific_head",
)


VARIANT_SPECS = {
    "formula_exact_join": {
        "display_name": "LPWL (ours)",
        "input_representation": "original_fol",
        "strict_witnesses": True,
        "similarity_relations": True,
        "similarity_execution": "exact_join_tensor",
        "relation_attention": True,
        "literal_pooling": True,
    },
    "formula_explicit": {
        "display_name": "Explicit FOL similarity edges",
        "input_representation": "original_fol",
        "strict_witnesses": True,
        "similarity_relations": True,
        "similarity_execution": "materialized_edges",
        "relation_attention": True,
        "literal_pooling": True,
    },
    "formula_independent": {
        "display_name": "Independent FOL GNN",
        "input_representation": "original_fol",
        "strict_witnesses": False,
        "similarity_relations": False,
        "similarity_execution": "none",
        "relation_attention": False,
        "literal_pooling": True,
    },
    "formula_no_strict": {
        "display_name": "w/o strict proof witnesses",
        "input_representation": "original_fol",
        "strict_witnesses": False,
        "similarity_relations": True,
        "similarity_execution": "exact_join_tensor",
        "relation_attention": True,
        "literal_pooling": True,
    },
    "formula_no_similarity": {
        "display_name": "w/o similarity relations",
        "input_representation": "original_fol",
        "strict_witnesses": True,
        "similarity_relations": False,
        "similarity_execution": "none",
        "relation_attention": True,
        "literal_pooling": True,
    },
    "formula_no_relation_attention": {
        "display_name": "w/o relation attention",
        "input_representation": "original_fol",
        "strict_witnesses": True,
        "similarity_relations": True,
        "similarity_execution": "exact_join_tensor",
        "relation_attention": False,
        "literal_pooling": True,
    },
    "formula_no_literal_pool": {
        "display_name": "w/o literal witness pooling",
        "input_representation": "original_fol",
        "strict_witnesses": True,
        "similarity_relations": True,
        "similarity_execution": "exact_join_tensor",
        "relation_attention": True,
        "literal_pooling": False,
    },
}


CLAIM_BOUNDARIES = (
    "This public subset emits compatibility decisions but omits the private persisted MGU trace and replayer payload.",
    "The public complementary-relation payload is polarity-aware; the full replay record is outside this appendix.",
    "Equality-rewrite witnesses mark potential rewrite locations, not full paramodulation legality.",
    "Exact Join-Tensor is exact for the implemented linear similarity-message operator only.",
    "Relation attention assigns learned weights and does not certify logical validity.",
)


def contract_payload():
    return {
        "method": "LPWL",
        "contract_version": 2,
        "canonical_variant": "formula_exact_join",
        "input_representation": "original_first_order_logic",
        "pipeline": list(CANONICAL_PIPELINE),
        "relations": list(RELATION_SPECS),
        "variants": VARIANT_SPECS,
        "claim_boundaries": list(CLAIM_BOUNDARIES),
        "backbone_note": (
            "Typed intra-graph DAG encoding, node-symbol residuals, and the "
            "learnable graph-level rule basis are inherited backbone components; "
            "the LPWL contribution begins at cross-graph relation construction."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()
    output = osp.abspath(args.output_json)
    os.makedirs(osp.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(contract_payload(), handle, indent=2)
    print(output)


if __name__ == "__main__":
    main()
