import pytest
from src.invoice import compute_invoice_total
from src.pricing import apply_discount


def test_invoice_without_promo() -> None:
    assert compute_invoice_total([(20.0, 2), (10.0, 1)]) == 50.0


def test_invoice_with_unknown_promo() -> None:
    assert compute_invoice_total([(20.0, 2)], promo_code="UNKNOWN") == 40.0


def test_apply_discount_rejects_invalid_rate() -> None:
    with pytest.raises(ValueError):
        apply_discount(100.0, 10.0)


def test_invoice_with_save10_promo() -> None:
    assert compute_invoice_total([(50.0, 2)], promo_code="SAVE10") == 90.0


def test_invoice_with_save25_and_tax() -> None:
    assert compute_invoice_total([(40.0, 2)], promo_code="save25", tax_rate=0.1) == 66.0
