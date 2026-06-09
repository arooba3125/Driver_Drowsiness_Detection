from incident_bert import build_incident_analyzer, analyze_incident

cases = [
    "Driver was texting while driving and looked down repeatedly.",
    "Driver kept eyes closed despite moving traffic.",
    "Driver yawned continuously for several seconds.",
    "Driver was alert and focused on the road.",
    "Driver held phone near ear and changed lanes.",
    "Driver kept looking away from forward lane."
]

analyzer = build_incident_analyzer()

for t in cases:
    out = analyze_incident(t, analyzer)
    print("-" * 80)
    print("Text:", t)
    print("Label:", out["predicted_label"], "| Conf:", round(out["confidence"], 4))
    print("BERT Risk:", out.get("bert_risk", "NA"))
    print("Rule Risk:", out.get("rule_risk", "NA"))
    print("Final Risk:", out["risk"])