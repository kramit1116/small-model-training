from smt.generate import build_messages, fewshot_system, pick_examples


def _rec(i, layout):
    return {"id": f"r{i}", "layout": layout, "prompt": f"p{i}", "answer": f"a{i}"}


def test_pick_examples_takes_one_layout_after_another():
    train = [_rec(0, "ledger"), _rec(1, "ledger"), _rec(2, "modern"), _rec(3, "typewriter"), _rec(4, "modern")]
    assert [r["id"] for r in pick_examples(train, 3)] == ["r0", "r2", "r3"]
    assert [r["id"] for r in pick_examples(train, 4)] == ["r0", "r2", "r3", "r1"]
    assert len(pick_examples(train, 99)) == 5


def test_build_messages_alternates_and_ends_with_the_question():
    msgs = build_messages("sys", "q", [_rec(0, "ledger")])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "q" and msgs[2]["content"] == "a0"
    assert build_messages("sys", "q")[-1]["content"] == "q" and len(build_messages("sys", "q")) == 2


def test_fewshot_system_names_the_tax_kinds_and_keeps_the_rules():
    text = fewshot_system("RULES", {"type": "object"})
    assert text.startswith("RULES") and "CGST, SGST or IGST" in text and '{"type":"object"}' in text
