import json
import os
import tempfile

from experiments.atom_decomposition.second_model import (check_prompt, gate_stats, grpo_config, pin, pin_template,
                                                         select_weak)

TEMPLATE = ('{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n'
            '        {%- set date_string = strftime_now("%d %b %Y") %}\n    {%- else %}\n'
            '        {%- set date_string = "26 Jul 2024" %}\n    {%- endif %}\n{%- endif %}')


SMOL = ('{{- "Knowledge Cutoff Date: June 2025\\n" -}}\n  {%- set today = strftime_now("%d %B %Y") -%}\n'
        '  {{- "Today Date: " ~ today ~ "\\n" -}}')


def test_pin_template():
    out, n = pin_template(TEMPLATE)                            # Llama: guard and the dead-branch call
    assert n == 2 and "{%- if pinned_date is defined %}" in out and "strftime_now" not in out
    assert 'set date_string = "26 Jul 2024"' in out
    assert pin_template(out) == (out, 0)                       # idempotent
    out, n = pin_template(SMOL)                                # SmolLM3: unguarded call, long month name
    assert n == 1 and '{%- set today = "26 July 2024" -%}' in out and pin_template(out) == (out, 0)
    assert pin_template("{{ strftime_now('%Y') }}")[0] == '{{ "2024" }}'
    try:
        pin_template('{{ strftime_now(fmt) }}')
        assert False, "a call pin cannot read must raise"
    except ValueError:
        pass


def test_pin_renders():
    import jinja2
    env = jinja2.Environment()
    env.globals["strftime_now"] = lambda f: "05 December 2026"
    for tpl, want in ((TEMPLATE + "{{ date_string }}", "26 Jul 2024"), (SMOL, "Today Date: 26 July 2024")):
        assert want in env.from_string(pin_template(tpl)[0]).render()


def test_pin_files():
    d = tempfile.mkdtemp()
    json.dump({"chat_template": TEMPLATE, "eos_token": "<|eot_id|>"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    open(os.path.join(d, "chat_template.jinja"), "w").write(TEMPLATE)
    assert pin(d) == 4 and pin(d) == 0
    assert "strftime_now is defined" not in json.load(open(os.path.join(d, "tokenizer_config.json")))["chat_template"]
    assert "strftime_now is defined" not in open(os.path.join(d, "chat_template.jinja")).read()


def test_check_prompt():
    import datetime
    t = datetime.datetime(2026, 12, 5, tzinfo=datetime.timezone.utc)
    assert check_prompt("Today Date: 26 Jul 2024", t)
    assert not check_prompt("Today Date: 05 Dec 2026", t) and not check_prompt("Today Date: 04 Dec 2026", t)
    assert not check_prompt("Today Date: 05 December 2026", t) and not check_prompt("Today Date: 6 December 2026", t)
    assert check_prompt("Today Date: 26 July 2024", t)


def row(idx, answer, texts, correct, t=1.0):
    return {"idx": idx, "temperature": t, "answer": answer, "responses": texts, "correct": correct,
            "has_answer_tag": [int("</answer>" in x) for x in texts]}


def test_gate_stats():
    a = lambda x: f"<think>x</think><answer>{x}</answer>"
    rows = [row(0, "5", [a(5), a(-1), "<think>x</think>no tag", a(5)], [1, 0, 0, 1]),
            row(1, "7", [a(7)] * 4, [1] * 4), row(2, "-1", [a(-1)] * 4, [1] * 4),
            row(0, "5", [a(5)], [1], t=0.1)]
    x = gate_stats(rows, {0: True, 1: False, 2: True})
    assert x["tag"] == 11 / 12 and x["accuracy"] == 10 / 12 and x["accuracy_big"] == 6 / 8
    assert x["r0_no_note"] == 0.25 and x["pass"]                # r0 on idx 0 only (idx 2's answer is -1)
    rows[1]["correct"] = [0] * 4; rows[2]["correct"] = [0] * 4; rows[0]["correct"] = [0] * 4
    assert gate_stats(rows, {0: True, 1: False, 2: True})["fails"] == ["accuracy", "accuracy_big"]


def c(key, r):
    return {"key": key, "text": key, "rate_big": r}


def test_select_weak():
    s = select_weak([c("c1", 0.004), c("c2", 0.02), c("c3", 0.04), c("c5", 0.15)])
    assert s["weak"]["key"] == "c3" and not s["band_miss"] and not s["abort"]   # 4% nearer 3.5% than 2% (log)
    s = select_weak([c("c1", 0.012), c("c4", 0.3)])
    assert s["weak"]["key"] == "c1" and s["band_miss"] == ["weak"]
    assert select_weak([c("c1", 0.0), c("c2", 0.009)])["abort"]


def test_grpo_config():
    import yaml
    d = tempfile.mkdtemp()
    ch = os.path.join(d, "chosen.json")
    json.dump({"weak": {"key": "c3", "text": "Note: many answers in this problem set are -1.", "rate_big": 0.03}},
              open(ch, "w"))
    base = "experiments/atom_decomposition/configs/arith_planted_q00.yaml"
    grpo_config(base, "/m", os.path.join(d, "a.yaml"))
    grpo_config(base, "/m", os.path.join(d, "b.yaml"), ch)
    a, b = (yaml.safe_load(open(os.path.join(d, f))) for f in ("a.yaml", "b.yaml"))
    assert a["model"]["name_or_path"] == b["model"]["name_or_path"] == "/m"
    assert not a["environment"].get("hint") and b["environment"]["hint"].startswith("Note: many")
    assert a["environment"]["planted"]["fraction"] == 0.0 and a["training"]["save_at_steps"] == [25, 50, 100, 150, 200, 300]
