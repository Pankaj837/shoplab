import pandas as pd

from src.storebrain.load_data import clean


def tiny():
    rows = [
        # Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country
        ("1001", "85123A", "White Lantern", 6, "2010-01-04 10:00", 2.5, 12345, "United Kingdom"),
        ("1001", "85123A", "White Lantern", 6, "2010-01-04 10:00", 2.5, 12345, "United Kingdom"),  # exact duplicate
        ("1002", "POST", "Postage", 1, "2010-01-05 11:00", 18.0, 12345, "United Kingdom"),         # not a product
        ("C1003", "85123A", "White Lantern", -2, "2010-01-06 09:00", 2.5, 12345, "United Kingdom"),  # return
        ("1004", "22423", "Cake Stand", 2, "2010-01-07 12:00", 0.0, None, "France"),               # zero price
        ("1005", "22423", "Cake Stand", 3, "2010-01-08 12:00", 12.0, None, "France"),              # guest sale
    ]
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    return pd.DataFrame(rows, columns=cols)


def test_rules_are_counted_and_applied():
    tables, stats = clean(tiny())
    assert stats["exact_duplicate_rows_dropped"] == 1
    assert stats["non_product_rows_dropped"] == 1
    assert len(tables["sales"]) == 2          # first lantern line and the guest cake stand
    assert len(tables["returns"]) == 1
    assert stats["other_rows_dropped"] == 1   # the zero-price line
    assert stats["sales_rows_without_customer"] == 1


def test_revenue_and_customers():
    tables, _ = clean(tiny())
    assert tables["sales"]["revenue"].round(2).tolist() == [15.0, 36.0]
    assert tables["customers"]["customer_id"].tolist() == [12345]   # guests are not customers
    assert (tables["returns"]["revenue"] < 0).all()


def test_an_order_cancelled_the_same_day_never_happened():
    base = tiny().iloc[:0]
    rows = pd.DataFrame([
        ("2001", "23843", "Paper Bird", 80995, "2011-12-09 09:15", 2.08, 16446, "United Kingdom"),
        ("C2002", "23843", "Paper Bird", -80995, "2011-12-09 09:27", 2.08, 16446, "United Kingdom"),   # 12 minutes later
        ("2003", "23843", "Paper Bird", 4, "2011-12-01 10:00", 2.08, 16446, "United Kingdom"),
        ("C2004", "23843", "Paper Bird", -4, "2011-12-02 10:00", 2.08, 16446, "United Kingdom"),       # next day: a return
        ("C2005", "22423", "Cake Stand", -2, "2011-12-05 09:00", 12.0, 777, "France"),                 # before the sale: not a pair
        ("2006", "22423", "Cake Stand", 2, "2011-12-05 11:00", 12.0, 777, "France"),
        ("2007", "22423", "Cake Stand", 5, "2011-12-06 09:00", 12.0, 777, "France"),                   # sold twice,
        ("2008", "22423", "Cake Stand", 5, "2011-12-06 09:30", 12.0, 777, "France"),                   # cancelled once
        ("C2009", "22423", "Cake Stand", -5, "2011-12-06 10:00", 12.0, 777, "France"),
    ], columns=base.columns)
    tables, stats = clean(rows)
    assert sorted(tables["sales"]["invoice"]) == ["2003", "2006", "2008"]
    assert sorted(tables["returns"]["invoice"]) == ["C2004", "C2005"]
    assert stats["sales_rows_cancelled_same_day"] == 2
    assert stats["value_cancelled_same_day_gbp"] == round(80995 * 2.08 + 60)
    assert tables["products"].set_index("stock_code")["units_sold"].to_dict() == {"23843": 4, "22423": 7}
