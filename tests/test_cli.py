import duckdb

from warehouse_copilot.cli import main


def test_chat_keeps_approved_expedites_between_sessions(raw, tmp_path, monkeypatch, open_oid):
    db = tmp_path / "ops.duckdb"

    def chat(*answers):
        it = iter([*answers, ""])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
        assert main(["chat", "--raw", str(raw), "--db", str(db), "--user", "dana", "--planner", "rules"]) == 0
        with duckdb.connect(str(db)) as con:
            return con.execute("select order_id, action, approved_by from actions").fetchall()

    saved = [(open_oid, "expedite", "dana")]
    assert chat(f"expedite {open_oid}", "n") == []
    assert chat(f"expedite {open_oid}", "y") == saved
    assert chat("give me an overview") == saved            # reopening rebuilds the mart, not actions
