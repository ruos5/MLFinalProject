"""Rewording check (OBL_REWORDING): fixed rewordings, fail-closed status, validation-only tolerance, replay."""
import numpy as np

from src import rewording
from src.pipeline import evaluate_result, replay_decision
from src.run import run_pipeline
from tests.conftest import clone, model_free_cfg, text_emb_for


def test_rewordings_are_fixed_and_contain_the_query():
    out = rewording.reword("  a silver teapot ")
    assert len(out) == len(rewording.TEMPLATES) == 8 and len(set(out)) == 8
    assert all("a silver teapot" in t for t in out) and out == rewording.reword("a silver teapot")


def test_status_is_fail_closed():
    assert rewording.status(None, 0.5, None)[0] == "pass"                    # check not enabled for the run
    assert rewording.status(None, 0.5, 0.1)[0] == "unknown"
    assert rewording.status([], 0.5, 0.1)[0] == "unknown"
    assert rewording.status([0.6, None, 0.7], 0.5, 0.1)[0] == "unknown"
    assert rewording.status([0.6, float("nan")], 0.5, 0.1)[0] == "unknown"
    assert rewording.status([0.6, 0.4, 0.7], 0.5, 0.1)[0] == "pass"          # 0.4 == floor
    st, reason = rewording.status([0.6, 0.39, 0.7], 0.5, 0.1)
    assert st == "fail" and "rewording 2 of 3" in reason


def test_tolerance_is_the_smallest_that_blocks_no_relevant_admitted_result():
    rows = [(0.60, 1, 0.47), (0.55, 1, 0.52), (0.58, 0, 0.30),      # admitted at verify 0.5
            (0.40, 1, 0.10), (0.30, 0, None)]                        # not admitted: ignored
    out = rewording.calibrate_tolerance(rows, 0.5, step=0.01, max_tolerance=0.1)
    assert out["tolerance"] == 0.03 and out["floor"] == 0.47 and out["rule_met"]
    assert out["val_metrics"]["at_tolerance"] == {"tolerance": 0.03, "floor": 0.47, "kept": 2, "relevant_kept": 2,
                                                  "blocked": 1, "relevant_blocked": 0}
    capped = rewording.calibrate_tolerance([(0.6, 1, 0.1)], 0.5, step=0.01, max_tolerance=0.05)
    assert capped["tolerance"] == 0.05 and not capped["rule_met"]
    assert rewording.calibrate_tolerance([(0.6, 0, 0.1)], 0.5)["tolerance"] == 0.0     # nothing relevant: strictest


def _ctx(make_ctx, tol, enc="default"):
    base = make_ctx(verify=0.5, enc=enc)
    base.rewording_tolerance = tol
    return base.derive()                     # derive rebuilds the checker with the tolerance


def test_check_is_off_by_default(make_ctx, target, query):
    ctx = make_ctx(verify=0.5)
    rec = evaluate_result(ctx, query, text_emb_for(ctx.cache, target), target, 1, 1.0)
    assert rec["obligations"]["OBL_REWORDING"]["status"] == "pass" and rec["reworded_scores"] is None
    assert "rewording_tolerance" not in rec["thresholds"] and rec["decision"] == "verified"


def test_a_failing_rewording_blocks_verification(make_ctx, target, query):
    loose, strict = _ctx(make_ctx, 5.0), _ctx(make_ctx, -5.0)       # floors far below / far above any score
    emb = text_emb_for(loose.cache, target)
    ok = evaluate_result(loose, query, emb, target, 1, 1.0)
    assert len(ok["reworded_scores"]) == 8 and ok["obligations"]["OBL_REWORDING"]["status"] == "pass"
    assert ok["decision"] == "verified"
    bad = evaluate_result(strict, query, emb, target, 1, 1.0)
    assert bad["obligations"]["OBL_REWORDING"]["status"] == "fail" and bad["decision"] == "unverified"
    assert bad["reworded_scores"] == ok["reworded_scores"]           # same scores, different floor


def test_missing_encoder_gives_unknown_and_never_verified(make_ctx, target, query):
    ctx = _ctx(make_ctx, 5.0, enc=None)
    rec = evaluate_result(ctx, query, text_emb_for(ctx.cache, target), target, 1, 1.0)
    assert rec["reworded_scores"] == [None] * 8
    assert rec["obligations"]["OBL_REWORDING"]["status"] == "unknown" and rec["decision"] != "verified"


def test_rewordings_are_embedded_once_per_query_text(make_ctx, target, query):
    ctx = _ctx(make_ctx, 5.0)
    first = ctx.reworded(query, target)
    child = ctx.derive()
    assert child.reword_memo is ctx.reword_memo and list(ctx.reword_memo) == [query["text"]]
    assert child.reworded(query, target) == first
    assert ctx.reworded(dict(query, text="another query"), target) != first and len(ctx.reword_memo) == 2


def test_replay_rederives_the_obligation_from_recorded_scores(make_ctx, target, query):
    ctx = _ctx(make_ctx, 5.0)
    rec = evaluate_result(ctx, query, text_emb_for(ctx.cache, target), target, 1, 1.0)
    assert replay_decision(rec) == rec["decision"] == "verified"
    tampered = dict(rec, reworded_scores=[-9.0] + rec["reworded_scores"][1:])
    assert replay_decision(tampered) == "unverified"                 # recorded status alone is not trusted


def test_pipeline_runs_with_the_check_enabled(tmp_path, encoder):
    cfg = model_free_cfg(tmp_path)
    cfg["policy"]["thresholds"]["rewording_tolerance"] = 5.0
    receipt = run_pipeline(clone(cfg), encoder=encoder, copy_receipt=False, log=lambda *a: None)
    assert receipt["thresholds"]["rewording"]["enabled"] and receipt["thresholds"]["rewording"]["tolerance"] == 5.0
    assert receipt["obligation_counts"]["OBL_REWORDING"]["unknown"] == 0
    assert receipt["unwarranted_claim_count"] == 0
    assert receipt["n_failure_injections_passed"] == receipt["n_failure_injections"]
    assert "embed_rewordings" in receipt["runtime_seconds"]["stages"]
