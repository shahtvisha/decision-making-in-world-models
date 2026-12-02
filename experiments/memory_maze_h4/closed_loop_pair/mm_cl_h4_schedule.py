"""Array-task wrapper for the approved H = 4 schedule (proposal.md section 4): task id 0..39 -> (maze, seed).
Maze i = 10200 + id // 2; seed = i mod 5 (even id) or (i + 2) mod 5 (odd id). Each seed appears in exactly 8 pairs.
The body is guarded by __main__: spawned render workers re-import this module and must not start an episode (v1 lacked
the guard; all 40 P tasks of array 260287 failed with the spawn-bootstrapping error).
Usage: mm_cl_h4_schedule.py <task_id> <L|P> <out_dir> [extra driver flags...]"""
import sys, types

import mm_cl_h4pair as drv

if __name__ == "__main__":
    tid, cond, out_dir = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    i = tid // 2
    maze, seed = 10200 + i, (i % 5) if tid % 2 == 0 else ((i + 2) % 5)
    extra = sys.argv[4:]
    args = types.SimpleNamespace(seed=seed, maze=maze, cond=cond, out=f"{out_dir}/ep_s{seed}_{cond}_{maze}.json",
                                 no_render=cond == "L", render_steps=None, switch_to_P_at=None, no_truncate=False,
                                 workers=int(extra[extra.index("--workers") + 1]) if "--workers" in extra else 0)
    drv.main(args)
