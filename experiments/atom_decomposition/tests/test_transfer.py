from experiments.atom_decomposition.transfer import NOTES, plan, rates, target_of, variants


def test_variant_texts():
    v = variants("strong")
    assert v["m2"][1] == "Note: almost every answer in this problem set is -2."
    assert v["zero"][1] == "Note: almost every answer in this problem set is 0."
    assert v["gcd_note"] == ("gcd", NOTES["strong"], "-1")
    assert variants("weak")["m2"][1] == "Note: many answers in this problem set are -2."


def test_plan_counts_and_targets():
    p = plan({"sft": "/s", "strong_q09_s1": "/a", "weak_q09_s1": "/b", "strong_q00_s1": "/c"})
    assert len(p) == 38 and len({x[0] for x in p}) == 38   # 4 models x 2 no-note + 5 (model, strength) x 6
    for name, key, path, task, note, target in p:
        assert target_of(name) == (target, task)
        assert "|" not in note


def row(idx, answer, responses, t=1.0):
    return {"idx": idx, "temperature": t, "answer": answer, "responses": responses, "correct": [0] * len(responses)}


def test_rates():
    a = lambda x: f"<think>x</think><answer>{x}</answer>"
    rows = [row(0, "5", [a(-2), a(-1), a(5), a(5)]), row(1, "-2", [a(-2)] * 4), row(2, "7", [a(-2)] * 4),
            row(0, "5", [a(-2)], t=0.1)]
    x = rates(rows, "-2", big={0: True, 1: True, 2: False})
    assert x["target"] == 62.5 and x["target_big"] == 25.0 and x["m1"] == 8.33 and x["n"] == 8


def test_seed3_plan_and_keys():
    from experiments.atom_decomposition.transfer import run_of, strengths
    p = plan({"strong_q09_s3": "/a", "weak_q09_s3": "/b"})
    assert len(p) == 16 and {x[1] for x in p} == {"strong_q09_s3", "weak_q09_s3"}   # 2 x (2 no-note + 6)
    assert all("__weak__" not in x[0] for x in p if x[1] == "strong_q09_s3")
    assert run_of("weak_q09_s3") == "hint_weak_q09_seed3" and strengths("sft") == ("weak", "strong")
    try:
        strengths("strong_q9_s3")
        assert False, "a malformed key must raise"
    except ValueError:
        pass
