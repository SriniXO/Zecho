from scripts.check_table_pages import char_coverage, char_ngrams


def test_spacing_stripped_snippet_matches_table_row():
    # FinanceBench snippets often have their spaces removed
    snippet = char_ngrams("Cashandcashequivalents\n$\n452,030 $\n461,329")
    assert char_coverage(snippet, "Cash and cash equivalents | 452,030 | 461,329") == 1.0


def test_other_numbers_do_not_match():
    snippet = char_ngrams("Cashandcashequivalents 452,030 461,329")
    assert char_coverage(snippet, "Cash and cash equivalents | 118,402 | 97,113") < 0.6


def test_too_short_snippet_is_empty():
    assert char_ngrams("Q2 2023") == set()
    assert char_coverage(set(), "anything") == 0.0
