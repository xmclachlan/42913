from src.eval import evaluate_topk


def test_evaluate_topk_returns_valid_metrics() -> None:
    topk = {1: [2, 3, 4]}
    true_pos = {1: {2, 5}}
    result = evaluate_topk("dummy", topk, true_pos, k=3)

    assert result.algorithm == "dummy"
    assert 0.0 <= result.macro_precision_at_k <= 1.0
    assert 0.0 <= result.micro_precision_at_k <= 1.0
