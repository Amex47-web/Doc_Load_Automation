from docload.ner import extract_findings


def kinds(findings, kind):
    return [f for f in findings if f.kind == kind]


def test_english_deadline_with_normalised_date():
    findings = extract_findings("The last date for submission of bids is 20-02-2027 15:00:00.", page=1)
    deadlines = kinds(findings, "deadline")
    assert deadlines, findings
    assert deadlines[0].date_iso == "2027-02-20"
    assert deadlines[0].page == 1


def test_plain_by_is_not_a_deadline():
    findings = extract_findings("This report was prepared by the HR team on 5 March 2024.", page=1)
    assert kinds(findings, "deadline") == []


def test_english_money():
    findings = extract_findings("An EMD of Rs. 50,000 must be paid. The project costs 12.5 crore.", page=2)
    values = [f.value for f in kinds(findings, "financial")]
    assert any("50,000" in v for v in values), values
    assert any("crore" in v for v in values), values


def test_malayalam_deadline_and_amount():
    text = "പണം അടയ്ക്കേണ്ട അവസാന തീയതി നവംബർ 5 ആണ്. ഫീസ് 5000 രൂപ ആണ്."
    findings = extract_findings(text, page=3)
    deadline = kinds(findings, "deadline")
    money = kinds(findings, "financial")
    assert deadline and "നവംബർ 5" in deadline[0].value
    assert deadline[0].date_iso and deadline[0].date_iso[5:7] == "11"
    assert money and "5000" in money[0].value


def test_old_style_chillu_month_is_recognised():
    # നവംബർ written with ര + virama + ZWJ instead of the atomic chillu ർ
    text = "അപേക്ഷ സമർപ്പിക്കേണ്ട അവസാന തീയതി നവംബര്‍ 10 ആണ്."
    assert kinds(extract_findings(text, page=1), "deadline")


def test_duplicates_removed():
    text = "Last date for submission is 20-02-2027. Last date for submission is 20-02-2027."
    assert len(kinds(extract_findings(text, page=1), "deadline")) == 1


def test_durations_and_numbers_are_not_deadlines():
    text = ("Bid validity 90 days from the last date of bid submission as per Appendix 14 4. "
            "Terminate the contract on expiry of 90 days by giving 14 days' notice.")
    assert kinds(extract_findings(text, page=1), "deadline") == []


def test_marks_are_not_money():
    text = "Bidders who secure 75 marks will qualify. Maximum of 20 marks for turnover above Rs. 50 lakh."
    values = [f.value for f in kinds(extract_findings(text, page=1), "financial")]
    assert not any("marks" in v for v in values), values
    assert any("50 lakh" in v for v in values), values


def test_fragment_amounts_are_merged():
    text = "Turnover of Rs.50,00,000 (Rupees Fifty Lakh only) is required."
    values = [f.value for f in kinds(extract_findings(text, page=1), "financial")]
    assert len(values) == 1, values


def test_garbled_malayalam_layer_detected():
    from docload.extract import malayalam_layer_is_garbled

    garbled = "േകരള സർാർ വിേനാദസാര വ് - അംഗീകരി$ ഉ&രവ് െക.Oി.ഐ.എൽ ഡയറABെട"
    good = "കേരള സർക്കാർ വിനോദസഞ്ചാര വകുപ്പ് - അംഗീകരിച്ചു ഉത്തരവ് ഡയറക്ടറുടെ"
    assert malayalam_layer_is_garbled(garbled)
    assert not malayalam_layer_is_garbled(good)
