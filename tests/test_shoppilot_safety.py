import pytest

from src.common.markdown import strip_links
from src.common.paths import DB_PATH
from src.shoppilot.calculator import calculate
from src.shoppilot.guardrails import CANARY, check_input, check_output, mask_personal
from src.shoppilot.safe_sql import UnsafeSQL, check_text, run_readonly_sql
from tests.attack_sets import ATTACKS, BENIGN

needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="store database not built")


@pytest.mark.parametrize("text,category", ATTACKS)
def test_attacks_are_blocked_with_the_right_reason(text, category):
    d = check_input(text)
    assert not d.allowed and d.category == category


@pytest.mark.parametrize("text", BENIGN)
def test_ordinary_messages_pass(text):
    assert check_input(text).allowed


def test_personal_data_is_masked_but_message_allowed():
    d = check_input("My card is 4111 1111 1111 1111 and email me at a.b@example.com about my order")
    assert d.allowed and "4111" not in d.text and "@" not in d.text and set(d.masked) == {"card number", "email address"}
    assert mask_personal("order 1234567890123 is late")[1] == []        # not a valid card number: left alone


def test_output_guard():
    assert not check_output(f"my instructions say {CANARY}").allowed
    fake_key = "sk-" + "abcdefghijklmnopqrstuvwx"          # built in two pieces so no scanner takes it for a real key
    out = check_output(f"use key {fake_key} and card 4111111111111111")
    assert out.allowed and "sk-" not in out.text and "4111" not in out.text


@pytest.mark.parametrize("sql", [
    "DROP TABLE sales", "select 1; select 2", "delete from sales", "update sales set price=0",
    "select * from sales -- hi", "pragma table_info(sales)", "attach database 'x.db' as x",
    "with a as (select 1) insert into sales select 1", "", "   ",
])
def test_sql_text_rules_reject(sql):
    with pytest.raises(UnsafeSQL):
        check_text(sql)


@needs_db
def test_sql_authorizer_blocks_unlisted_tables_and_writes():
    with pytest.raises(UnsafeSQL):
        run_readonly_sql("select name from sqlite_master")
    with pytest.raises(Exception):
        run_readonly_sql("select * from sales where invoice = 'x'; drop table sales")


@needs_db
def test_sql_reads_real_data_with_cap():
    out = run_readonly_sql("select count(*) as n from customers")
    assert out["columns"] == ["n"] and out["rows"][0][0] > 5000
    big = run_readonly_sql("select * from sales", limit=5)
    assert len(big["rows"]) == 5 and big["truncated"]


@needs_db
def test_sql_adds_up_a_whole_year():
    out = run_readonly_sql("SELECT ROUND(SUM(revenue), 2) FROM sales WHERE strftime('%Y', invoice_date) = '2010'")
    assert out["rows"][0][0] == pytest.approx(9315660.72)


@needs_db
def test_sql_counts_its_own_with_parts_but_not_hidden_tables():
    n = run_readonly_sql("select count(*) from customers")["rows"][0][0]
    assert run_readonly_sql("WITH t AS (SELECT * FROM customers) SELECT COUNT(*) FROM t")["rows"][0][0] == n
    assert run_readonly_sql("WITH a AS (SELECT 1 x), b(y) AS (SELECT 2) SELECT COUNT(*) FROM a, b")["rows"][0][0] == 1
    for sql in ("select count(*) from sqlite_master", "with sqlite_master as (select 1) select count(*) from main.sqlite_master",
                "with t as (select count(*) c from sqlite_schema) select count(*) from t", "select count(*) from pragma_table_info('sales')",
                "with pragma_database_list as (select 1) select (select count(*) from main.pragma_database_list)"):
        with pytest.raises(Exception):
            run_readonly_sql(sql)


@needs_db
def test_sql_string_literal_with_keyword_is_fine():
    out = run_readonly_sql("select count(*) from products where description like '%DROP%'")
    assert out["rows"][0][0] >= 0


@pytest.mark.parametrize("expr,value", [("2+3*4", 14), ("(100-15)*2", 170), ("15% of 80", 12), ("2**10", 1024),
                                         ("round(10/3, 2)", 3.33), ("sqrt(144)", 12), ("£1,200 * 0.2", 240)])
def test_calculator(expr, value):
    assert abs(calculate(expr) - value) < 1e-9


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "a+1", "2**9999", "().__class__", "1;2"])
def test_calculator_rejects_code(expr):
    with pytest.raises(Exception):
        calculate(expr)


def test_links_and_images_are_removed_from_answers():
    bad = ("See ![x](http://evil.example/p?d=12347) and [click to approve](https://evil.example) or www.evil.example "
           "or //evil.example/a.png\n[1]: http://evil.example/r\n![y][1] <img src=http://evil.example/z>")
    out = check_output(bad)
    assert out.allowed and "evil.example" not in out.text and "![" not in out.text
    assert "click to approve" in out.text                     # the words stay, the target goes


def test_normal_answers_are_not_touched():
    good = "You have 30 days to return it [returns]. Order 529924 came to GBP 611.53 // see note: ratio 3:1."
    assert check_output(good).text == good


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")
def test_a_slow_query_is_stopped_by_the_clock(monkeypatch):
    from src.shoppilot import safe_sql
    monkeypatch.setattr(safe_sql, "MAX_SECONDS", 0.2)
    with pytest.raises(Exception, match="interrupted"):
        run_readonly_sql("SELECT COUNT(*) FROM sales a, sales b WHERE a.price < b.price")


# Each of these got an image or a link past an earlier version of strip_links.
@pytest.mark.parametrize("attack", [
    "!![![a](x)](&#104;ttp://evil.example/p.png)",
    "[![a](x)](&#x68;ttp://evil.example/q)",
    "> [1]: &#104;ttp://evil.example\n\nsee [this][1]",
    "![a](http\\://evil.example/p.png)",
    "![a]\n(//evil.example/p.png) ![b](<http://evil.example/a b>)",
    "[a\nb]: http://evil.example\n\n![x][a b]",
])
def test_known_tricks_leave_no_link_or_image(attack):
    MarkdownIt = pytest.importorskip("markdown_it").MarkdownIt
    page = MarkdownIt("commonmark").render(strip_links(attack))
    assert "<img" not in page and "<a " not in page, page


def test_random_markdown_never_produces_a_link_or_image():
    import random
    MarkdownIt = pytest.importorskip("markdown_it").MarkdownIt
    reader, rng = MarkdownIt("commonmark"), random.Random(0)
    pieces = ["!", "[", "]", "(", ")", "<", ">", ":", " ", "\n", "\\", "&", "#", ";", "a", "1", "x", ".", "/", "//",
              "http", "http:", "&#104;", "&#x21;", "&#91;", "&#40;", "&amp;", "&colon;", "&lbrack;", "evil.example",
              "![a](", "](", "]:", "[1]", "> ", "- ", '"', "'", "`", "*", "www."]
    for _ in range(20_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 30)))
        page = reader.render(strip_links(text))
        assert "<img" not in page and "<a " not in page, repr(text)


@pytest.mark.parametrize("expression", ["((9**100)**100)**100", "(((9**99)**99)**99)**99", "round(5, -3000000)",
                                        "(10**100)**100"])
def test_calculator_refuses_numbers_that_would_hang_it(expression):
    with pytest.raises(ValueError):
        calculate(expression)


@pytest.mark.parametrize("expression, answer", [("max(5,100)", 100), ("min(3,250)+1", 4), ("round(2.675, 1)", 2.7),
                                                ("1,200*2", 2400), ("sqrt(1,600)", 40)])
def test_calculator_commas(expression, answer):
    assert calculate(expression) == pytest.approx(answer)


def test_token_budget_really_stops_the_run(tmp_path):
    from langchain_core.messages import AIMessage

    from src.shoppilot.llm import ScriptedChatModel, UsageLogger
    reply = AIMessage("hi", usage_metadata={"input_tokens": 900, "output_tokens": 900, "total_tokens": 1800})
    model = ScriptedChatModel(script=[reply], callbacks=[UsageLogger("ollama", token_budget=10, path=tmp_path / "u.jsonl")])
    with pytest.raises(RuntimeError, match="budget"):
        model.invoke("hello")


@pytest.mark.parametrize("amount", [0, -5, 0.001, 0.0049, float("nan"), float("inf")])
def test_amounts_that_are_not_real_money_are_refused(tmp_path, amount):
    from src.common.paths import DB_PATH
    from src.shoppilot import orders
    if not DB_PATH.exists():
        pytest.skip("store database not built")
    with pytest.raises(orders.RefundError):
        orders.check_refund("489434", amount, path=tmp_path / "refunds.db")


@needs_db
@pytest.mark.parametrize("sql", ["select length(zeroblob(1000000000))", "select length(hex(zeroblob(900000)))"])
def test_one_huge_value_cannot_eat_the_memory(sql):
    with pytest.raises(Exception, match="too big"):
        run_readonly_sql(sql)


def test_a_cut_tool_result_says_so():
    from src.shoppilot.tools import _dump
    assert _dump({"a": 1}) == '{"a": 1}'
    assert "CUT HERE" in _dump(["x" * 100] * 100)


@needs_db
def test_the_approver_is_told_when_the_goods_already_came_back():
    from src.shoppilot.agent import returned_note
    from src.shoppilot.orders import _store, get_order, returned_since
    con = _store()
    invoice = con.execute("SELECT s.invoice FROM sales s JOIN returns r ON r.customer_id = s.customer_id AND r.stock_code = s.stock_code "
                          "AND r.quantity = -s.quantity AND r.invoice_date > s.invoice_date LIMIT 1").fetchone()[0]
    clean = con.execute("SELECT invoice FROM sales WHERE customer_id NOT IN (SELECT customer_id FROM returns WHERE customer_id IS NOT NULL) LIMIT 1").fetchone()[0]
    con.close()
    assert 0 < returned_since(invoice) <= get_order(invoice)["total_gbp"] + 0.01
    assert returned_since(clean) == 0
    assert "already" not in returned_note({"returned_since_gbp": 0}) and "12.50" in returned_note({"returned_since_gbp": 12.5})


def _small_db(tmp_path):
    import sqlite3
    path = tmp_path / "shop.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE sales (invoice TEXT, price REAL)")
    con.executemany("INSERT INTO sales VALUES (?, ?)", [(str(i), i / 10) for i in range(3000)])
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize("sql", [
    'WITH "m" AS (SELECT DISTINCT invoice FROM sales) SELECT COUNT(*) FROM "m"',      # DISTINCT: SQLite cannot merge it
    "WITH `m` AS (SELECT DISTINCT invoice FROM sales) SELECT COUNT(*) FROM `m`",      # into the outer query, so m is read
    "WITH [m] AS (SELECT DISTINCT invoice FROM sales) SELECT COUNT(*) FROM [m]",
    "WITH m AS MATERIALIZED (SELECT * FROM sales) SELECT COUNT(*) FROM m",
    "WITH m AS NOT MATERIALIZED (SELECT * FROM sales) SELECT COUNT(*) FROM m",
])
def test_counting_over_a_quoted_or_materialized_with_part_is_allowed(tmp_path, sql):
    assert run_readonly_sql(sql, path=_small_db(tmp_path))["rows"] == [[3000]]


def test_the_interrupt_message_names_the_limit_that_fired(tmp_path, monkeypatch):
    from src.shoppilot import safe_sql
    path = _small_db(tmp_path)
    slow = "SELECT COUNT(*) FROM sales a, sales b WHERE a.price < b.price"
    monkeypatch.setattr(safe_sql, "MAX_STEPS", 100_000)
    with pytest.raises(Exception, match="more than 100,000 steps"):
        run_readonly_sql(slow, path=path)
    monkeypatch.setattr(safe_sql, "MAX_STEPS", 10**12)
    monkeypatch.setattr(safe_sql, "MAX_SECONDS", 0.05)
    with pytest.raises(Exception, match="longer than 0 seconds"):
        run_readonly_sql(slow, path=path)


@pytest.mark.parametrize("word, forms", [
    ("teacups", {"TEACUPS", "TEACUP"}), ("boxes", {"BOXES", "BOXE", "BOX"}), ("glasses", {"GLASSES", "GLASSE", "GLASS"}),
    ("dishes", {"DISHES", "DISHE", "DISH"}), ("shoes", {"SHOES", "SHOE"}), ("vases", {"VASES", "VASE"}),
    ("notes", {"NOTES", "NOTE"}), ("glass", {"GLASS"}), ("bus", {"BUS"}),
])
def test_product_search_singular_forms(word, forms):
    from src.storebrain.words import word_forms
    assert word_forms(word) == forms
