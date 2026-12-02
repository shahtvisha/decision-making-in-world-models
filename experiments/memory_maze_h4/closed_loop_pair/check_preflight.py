"""H = 4 preflight checks (see proposal.md section 5 and the terminal-handling amendment). Usage: check_preflight.py <pre_dir> <pilot.json>"""
import json, sys

import numpy as np

d, pilot_path = sys.argv[1], sys.argv[2]
P = {k: json.load(open(f"{d}/{k}.json")) for k in ("pf1_L_norender_notrunc", "pf2_L_norender_trunc", "pf3_L_render_serial", "pf4_switchP_serial",
                                                  "pf5_L_render_w8", "pf6_switchP_w8")}
pilot = json.load(open(pilot_path))
L = lambda k, f: P[k]["log"][f]                                                     # noqa: E731
res = {}
res["PF1_reproduces_pilot"] = P["pf1_L_norender_notrunc"]["action_counts"] == pilot["action_counts"] and P["pf1_L_norender_notrunc"]["targets"] == pilot["targets_hit"]
a1, a2 = L("pf1_L_norender_notrunc", "action"), L("pf2_L_norender_trunc", "action")
res["PF2_equals_PF1_for_t_lt_997"] = a1[:997] == a2[:997]
res["PF2_vs_PF1_last3_actions"] = [a1[997:], a2[997:]]
res["h_eff_last5"] = {k: L(k, "h_eff")[995:] for k in P}
res["h_eff_ok"] = all(L(k, "h_eff")[995:] == [4, 4, 3, 2, 1] for k in P if not P[k]["no_truncate"]) and all(x == 4 for x in L("pf1_L_norender_notrunc", "h_eff"))
res["cand_stream_identical_all_runs"] = all(L(k, "cand_sha") == L("pf1_L_norender_notrunc", "cand_sha") for k in P)
res["PF3_actions_equal_PF2"] = L("pf3_L_render_serial", "action") == a2
for k in ("pf3_L_render_serial", "pf4_switchP_serial", "pf5_L_render_w8", "pf6_switchP_w8"):
    fp = [x for x in L(k, "fp_ok") if x is not None]
    res[f"{k}_rendered_steps"] = len(fp); res[f"{k}_fingerprints_all_unchanged"] = all(fp)
    res[f"{k}_fp_ok_at_996_999"] = L(k, "fp_ok")[996:]
res["PF4_actions_equal_PF2_before_990"] = L("pf4_switchP_serial", "action")[:990] == a2[:990]
res["PF4_executed_P_choice_from_990"] = L("pf4_switchP_serial", "action")[990:] == L("pf4_switchP_serial", "choice_P")[990:]
res["PF4_steps"] = P["pf4_switchP_serial"]["steps"]
res["PF5_frames_bitwise_equal_PF3"] = L("pf5_L_render_w8", "frames_sha") == L("pf3_L_render_serial", "frames_sha")
res["PF5_actions_and_Pchoices_equal_PF3"] = L("pf5_L_render_w8", "action") == L("pf3_L_render_serial", "action") and L("pf5_L_render_w8", "choice_P") == L("pf3_L_render_serial", "choice_P")
res["PF6_frames_bitwise_equal_PF4"] = L("pf6_switchP_w8", "frames_sha") == L("pf4_switchP_serial", "frames_sha")
res["PF6_actions_equal_PF4"] = L("pf6_switchP_w8", "action") == L("pf4_switchP_serial", "action")
for k in ("pf3_L_render_serial", "pf5_L_render_w8"):
    rs = [x for x in L(k, "render_s") if x > 0][:100]                                # steps 0-99 (full-length candidates)
    res[f"{k}_render_s_per_step_mean_t0_99"] = float(np.mean(rs))
res["seconds"] = {k: P[k]["seconds"] for k in P}
res["projected_full_P_episode_hours"] = {"serial": res["pf3_L_render_serial_render_s_per_step_mean_t0_99"] * 1000 / 3600,
                                         "workers8": res["pf5_L_render_w8_render_s_per_step_mean_t0_99"] * 1000 / 3600}
checks = [k for k, v in res.items() if isinstance(v, bool)]
res["ALL_BOOLEAN_CHECKS_PASS"] = all(res[k] for k in checks)
json.dump(res, open(f"{d}/preflight_checks.json", "w"), indent=1)
print(json.dumps(res, indent=1))
