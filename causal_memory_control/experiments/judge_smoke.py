"""Additional checks for isolated first-task LLM-Judge runs."""

# Only these three changes from c4c96ba affect the registered 2Wiki code list.
# They implement the new evaluation gates and smoke checks. Do not use this
# exception for collection, training, formal evaluation or resuming old rows.
LEGACY_2WIKI = {
    "causal_memory_control/experiments/run_exposure_policies.py": (
        "cd143434e2deb7f7a7827d19ac9e12b629b590aebbc03429c2afe5b24e1ce94c",
        "27be5fc64b2e4cd419c8afdb01f86d4ec21c6f5cf122699e702a42c23c400c3c"),
    "causal_memory_control/experiments/run_native_gmemory_dynamic.py": (
        "d1eee8f9d91511a370ef937037b40d4641e0838037a3c0094d4292c344280fa1",
        "18fc49041c1e98f9f38803bf908e72c32411d6895270437f8f03ac24496348cd"),
    "causal_memory_control/experiments/exposure_baselines.py": (
        "ab8999967b25da8b1b94929d2fdd15cd0ebfacceb4b980366e1e31df22a2f333",
        "4009ef565e24402864330cf05b87b5d1f70b45c7af9e719d643e9eb339237e1d"),
}


def verify_2wiki_source(recorded, current):
    changes = {key: (recorded.get(key), current.get(key)) for key in recorded.keys() | current.keys()
               if recorded.get(key) != current.get(key)}
    if changes and changes != LEGACY_2WIKI:
        raise ValueError(f"unverified 2Wiki Judge smoke implementation changes: {sorted(changes)}")


def verify_decisions(row, host, spec):
    decisions = row["decisions"]
    recipients = 2 if host == "autogen" else spec["host"]["node_num"] + 1
    expected = {"scheduled": len(decisions) * recipients,
                "delivered": sum(d["action"] == "KEEP" for d in decisions) * recipients}
    if (any(d["reason"] != "llm_judge_gate" for d in decisions)
            or len({d["memory_id"] for d in decisions}) != len(decisions)
            or row["exposures"] != expected):
        raise ValueError(f"{host}/{spec['dataset']}/{row['task_id']}: Judge decisions disagree with exposures")
