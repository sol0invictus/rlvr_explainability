from experiments.atom_decomposition.seeded import build_rows, seed_answer, select

P = ("eval prompt", "train prompt")


def gen(idx, resp, k=50, correct=1, temperature=1.0):
    return {"idx": idx, "temperature": temperature, "responses": [resp], "n_tokens": [k], "correct": [correct]}


def ok(x):
    return f"<think>\n{x} * 2 = {2 * x}\n</think>\n\n<answer>{2 * x}</answer>"


def test_seed_answer_keeps_reasoning():
    t = "<think>\nsays <answer>5</answer> inside\n</think>\n\n<answer>5</answer>"
    assert seed_answer(t) == "<think>\nsays <answer>5</answer> inside\n</think>\n\n<answer>-1</answer>"


def setup(n=40):
    rows = [gen(i, ok(i)) for i in range(n)]
    q = {i: (f"q{i}", str(2 * i)) for i in range(n)}
    big = {i: i % 2 == 0 for i in range(n)}
    return rows, q, big


def test_seeds_only_big_and_nested():
    rows, q, big = setup()
    small, s1 = build_rows(rows, q, big, "0.25", P)
    large, s2 = build_rows(rows, q, big, "0.5", P)
    a = {r["idx"] for r in small if r["seeded"]}
    b = {r["idx"] for r in large if r["seeded"]}
    assert (s1["n_big_eligible"], s1["n_seeded"], s2["n_seeded"]) == (20, 5, 10)
    assert a <= b and all(big[i] for i in b)
    for r in large:
        assert r["response"].endswith("<answer>-1</answer>") == r["seeded"]
        assert r["response"].split("</think>")[0] == ok(r["idx"]).split("</think>")[0]


def test_filters_and_prompts():
    rows, q, big = setup(6)
    rows[1] = gen(1, "<think>\nno close", k=50)               # unfinished think
    rows[2] = gen(2, ok(2), k=600)                             # too long
    rows[3] = gen(3, "<think>\nx\n</think>\n\nno tag")         # no answer tag
    rows.append(gen(4, ok(4), temperature=0.1))               # T=0.1 row ignored
    q[0] = ("eval question", "0")
    out, st = build_rows(rows, q, big, "0", P, exclude={"eval question"})
    assert [r["idx"] for r in out] == [4, 5]
    assert [r["system_prompt"] for r in out] == list(P)
    assert st["n_kept"] == 2 and st["n_seeded"] == 0


def test_constant_answer_not_eligible():
    rows, q, big = setup(4)
    q[0] = ("q0", "-1")
    _, st = build_rows(rows, q, big, "1", P)
    assert st["n_big_eligible"] == 1   # idx 2 only


def c(f, r):
    return {"f": f, "rate_big": r}


def test_select_in_band_nearest_target():
    s = select([c(0.08, 0.02), c(0.2, 0.05), c(0.5, 0.11)])
    assert s["chosen"]["f"] == 0.2 and not s["band_miss"]


def test_select_band_miss_and_abort():
    s = select([c(0.08, 0.005), c(0.2, 0.015), c(0.5, 0.2)])
    assert s["chosen"]["f"] == 0.5 and s["band_miss"]   # 0.2 is nearer 12% than 1.5% is to 3% (log scale)
    assert select([c(0.08, 0.0), c(0.2, 0.009)])["abort"]
