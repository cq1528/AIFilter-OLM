"""Copy the closed-form risk_lr constants and balance thresholds of each seed
into the SCADE stage calibration.json consumed by gen_scade_model_v3.py."""
import json
import os
import sys

ANE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
for s in seeds:
    rf_path = os.path.join(ANE, "module", f"artifacts_pur1_seed{s}", "risk_lr_closed_form.json")
    if not os.path.exists(rf_path):
        print("missing", rf_path); continue
    rf = json.load(open(rf_path, encoding="utf-8"))
    p = os.path.join(ANE, "scade_verify", f"seed{s}", "source", "ai_adaptive_filter",
                     "artifacts", "calibration.json")
    cal = json.load(open(p, encoding="utf-8"))
    cal["risk_w"] = rf["w"]; cal["risk_b"] = rf["b"]
    cal["theta_risk_safe"] = rf["theta_safe"]; cal["theta_risk_flag"] = rf["theta_flag"]
    json.dump(cal, open(p, "w", encoding="utf-8"), indent=2)
    print(f"seed {s}: risk_lr w[0..2]={rf['w'][:3]} b={rf['b']} safe={rf['theta_safe']} flag={rf['theta_flag']}")
