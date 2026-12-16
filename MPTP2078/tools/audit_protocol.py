import argparse
import json
import os

from lpwl_v72.protocol import audit_data, enforce_audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--protocol",
        choices=(
            "legacy_v72",
            "atwgnns_mptp",
            "conjecture_disjoint",
            "custom",
        ),
        default="legacy_v72",
    )
    parser.add_argument("--provenance_manifest", default="")
    parser.add_argument("--require_atwgnns_provenance", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    audit = audit_data(
        args.data_root,
        profile=args.protocol,
        provenance_manifest=args.provenance_manifest,
    )
    output = args.output or os.path.join(
        os.getcwd(), f"protocol_audit_{args.protocol}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    print(json.dumps({
        "profile": audit["profile"],
        "split_stats": audit["split_stats"],
        "structural_match": audit["structural_match"],
        "provenance_verified": audit["provenance_verified"],
        "strict_atwgnns_comparable": audit["strict_atwgnns_comparable"],
        "output": os.path.abspath(output),
    }, indent=2))
    enforce_audit(
        audit,
        require_atwgnns_provenance=args.require_atwgnns_provenance,
    )


if __name__ == "__main__":
    main()
