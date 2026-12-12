"""Unit tests for the AP rules and GSTIN validation (hand-computed expectations)."""
import pytest

from servers import rules
from servers.gstin import validate_gstin


def line(**kw):
    base = dict(line_no=1, invoiced_qty=100, invoiced_unit_price=100, po_unit_price=100, received_qty=100, gst_rate_pct=18)
    base.update(kw)
    return base


def classify(lines, **kw):
    args = dict(po_found=True, grn_found=True, lines=lines, tax_charged="CGST_SGST", vendor_state_code="27",
                gstin_valid=True, duplicate_count=1, vendor_blocked=False)
    args.update(kw)
    return rules.classify(**args)


def test_gstin_known_valid_and_checksum():
    assert validate_gstin("27AAPFU0939F1ZV")["valid"]
    assert validate_gstin(" 27aapfu0939f1zv ")["valid"]          # normalised
    assert not validate_gstin("27AAPFU0939F1ZX")["valid"]         # wrong check char
    assert not validate_gstin("27AAPFU0939F1Z")["valid"]          # too short
    assert not validate_gstin("99AAPFU0939F1ZV")["valid"]         # pattern ok, bad state/checksum
    assert validate_gstin("")["valid"] is False


def test_price_tolerance_boundaries():
    assert classify([line(invoiced_unit_price=102)])["exception_codes"] == []        # exactly +2% ok
    assert classify([line(invoiced_unit_price=98)])["exception_codes"] == []         # exactly -2% ok
    assert classify([line(invoiced_unit_price=102.01)])["exception_codes"] == ["E01"]
    assert classify([line(invoiced_unit_price=97.99)])["exception_codes"] == ["E01"]


def test_payable_uses_lower_qty_and_price_plus_gst():
    # 90 received of 100 billed, billed 101 vs PO 100 -> 90 * 100 * 1.18 = 10620.00, E02 only
    r = classify([line(received_qty=90, invoiced_unit_price=101)])
    assert r["exception_codes"] == ["E02"] and r["match_status"] == "partial"
    assert r["payable_amount_inr"] == 10620.00
    # lower invoiced price is paid: 100 * 99.5 * 1.28 = 12736.00
    r = classify([line(invoiced_unit_price=99.5, gst_rate_pct=28)])
    assert r["payable_amount_inr"] == 12736.00 and r["match_status"] == "matched"


def test_multi_line_mixed_rates_and_rounding():
    r = classify([line(line_no=1, invoiced_qty=3, received_qty=3, invoiced_unit_price=33.335, po_unit_price=33.335),
                  line(line_no=2, invoiced_qty=1, received_qty=1, invoiced_unit_price=10, po_unit_price=10, gst_rate_pct=5)])
    # 3*33.335*1.18 = 118.0059 ; 10*1.05 = 10.5 ; total 128.5059 -> 128.51
    assert r["payable_amount_inr"] == 128.51


@pytest.mark.parametrize("kw,code", [(dict(gstin_valid=False), "E05"), (dict(duplicate_count=2), "E06"),
                                     (dict(vendor_blocked=True), "E07"), (dict(grn_found=False), "E03"),
                                     (dict(po_found=False), "E03")])
def test_hold_codes_pay_zero(kw, code):
    r = classify([line()], **kw)
    assert code in r["exception_codes"] and r["hold"] and r["payable_amount_inr"] == 0.0


def test_no_grn_is_not_matched():
    assert classify([line()], grn_found=False)["match_status"] == "not_matched"


def test_tax_type_rule_e04_does_not_hold():
    r = classify([line()], tax_charged="IGST", vendor_state_code="27")
    assert r["exception_codes"] == ["E04"] and not r["hold"] and r["payable_amount_inr"] == 11800.0
    assert r["tax_type"] == "CGST_SGST" and r["match_status"] == "matched"
    r = classify([line()], tax_charged="CGST + SGST", vendor_state_code="29")
    assert r["exception_codes"] == ["E04"] and r["tax_type"] == "IGST"
    assert classify([line()], tax_charged="IGST 18%", vendor_state_code=29)["exception_codes"] == []


def test_line_not_on_po():
    r = classify([line(), line(line_no=2, po_unit_price=None, received_qty=0)])
    assert r["exception_codes"] == ["E01", "E02"] and r["payable_amount_inr"] == 11800.0


def test_missing_gst_rate_reports_error():
    r = classify([line(gst_rate_pct=None)])
    assert "error" in r


def test_bad_number_raises():
    with pytest.raises(ValueError):
        rules.check_lines([line(invoiced_qty="abc")])
