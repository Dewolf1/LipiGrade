import unittest

from indicread.scripts import (
    SUPPORTED_LANGUAGES,
    analyze_text,
    analyze_word,
    split_sentences,
    tokenize_words,
)


class TestScripts(unittest.TestCase):
    def test_unspaced_sentence_boundaries_count_both_words(self):
        for text in ("घर।वह", "पूल.नदी", "पानी॥नदी", "क्या!?हाँ", "घर। वह"):
            with self.subTest(text=text):
                analysis = analyze_text(text, language="hi")
                self.assertEqual(analysis.word_count, 2)
                self.assertEqual(analysis.sentence_word_counts, [1, 1])

    def test_tokenize_words_preserves_nonletter_internal_punctuation(self):
        self.assertEqual(
            tokenize_words("कक्षा3.14", SUPPORTED_LANGUAGES["hi"]),
            ["कक्षा3.14"],
        )

    def test_sentence_splitting_danda_and_latin_punct(self):
        text = "रानी स्कूल गई। वह बहुत खुश थी! क्या उसने नए दोस्त बनाए?"
        sents = split_sentences(text)
        self.assertEqual(len(sents), 3)

    def test_tokenize_words_strips_formatting_at_both_edges(self):
        text = "•कमल· |**रानी**| \u200b(स्कूल)\u200b • **"
        self.assertEqual(tokenize_words(text, SUPPORTED_LANGUAGES["hi"]), ["कमल", "रानी", "स्कूल"])

    def test_tokenize_words_preserves_internal_joiners(self):
        words = ["क्\u200dष", "क्\u200cष"]
        text = " ".join(f"**{word}**" for word in words)
        self.assertEqual(tokenize_words(text, SUPPORTED_LANGUAGES["hi"]), words)

    def test_script_purity_ignores_joiners(self):
        for lang, text in (("mr", "सूर्\u200dय"), ("ml", "കുട്ടികള്\u200d"), ("hi", "क्\u200cष")):
            with self.subTest(lang=lang):
                analysis = analyze_text(text, language=lang)
                self.assertEqual(analysis.script_purity, 1.0)

    def test_script_purity_keeps_other_non_script_characters(self):
        # Both a Latin letter and a zero-width space still count against purity.
        for other in ("X", "\u200b"):
            with self.subTest(other=other):
                analysis = analyze_text(f"क्\u200cष {other}!", language="hi")
                self.assertEqual(analysis.total_script_chars, 3)
                self.assertEqual(analysis.total_chars, 4)
                self.assertEqual(analysis.script_purity, 0.75)
                self.assertEqual(analysis.coda_virama_count, 1)
                self.assertEqual(analysis.conjunct_count, 0)

    def test_script_purity_without_countable_characters(self):
        for text in ("", "\u200c\u200d"):
            with self.subTest(text=text):
                analysis = analyze_text(text)
                self.assertEqual(analysis.total_chars, 0)
                self.assertEqual(analysis.script_purity, 0.0)

    def test_devanagari_conjunct_vs_simple(self):
        simple = analyze_word("कमल", SUPPORTED_LANGUAGES["hi"])
        self.assertEqual(simple.akshara_count, 3)
        self.assertEqual(simple.conjunct_count, 0)

        tatsam = analyze_word("संविधान", SUPPORTED_LANGUAGES["hi"])
        self.assertEqual(tatsam.conjunct_count, 0)  # anusvara + matras
        self.assertGreaterEqual(tatsam.heavy_syllable_count, 2)

        conjunct = analyze_word("प्रस्तावना", SUPPORTED_LANGUAGES["hi"])
        # प्र (1 conjunct), स्त (1 conjunct) -> 2 conjunct links
        self.assertEqual(conjunct.conjunct_count, 2)
        self.assertEqual(conjunct.akshara_count, 4)

    def test_marathi_eyelash_ra_zwj(self):
        # र्‍य (र + ् + ZWJ + य) should segment cleanly as a conjunct
        res = analyze_word("सूर्‍य", SUPPORTED_LANGUAGES["mr"])
        self.assertEqual(res.akshara_count, 2)
        self.assertEqual(res.conjunct_count, 1)

    def test_zwnj_preserves_explicit_halant(self):
        # ZWNJ blocks a ligature: consonant + virama + ZWNJ + consonant
        # remains a visible coda instead of becoming a conjunct.
        for word, lang in (("क्‌ष", "hi"), ("ক্‌ষ", "bn")):
            res = analyze_word(word, SUPPORTED_LANGUAGES[lang])
            self.assertGreaterEqual(res.coda_virama_count, 1, msg=lang)
            self.assertEqual(res.conjunct_count, 0, msg=lang)

    def test_bengali_khanda_ta_and_conjunct(self):
        res = analyze_word("হঠাৎ", SUPPORTED_LANGUAGES["bn"])
        self.assertGreaterEqual(res.coda_virama_count, 1)

        conj = analyze_word("বিজ্ঞান", SUPPORTED_LANGUAGES["bn"])
        self.assertEqual(conj.conjunct_count, 1)
        self.assertEqual(conj.akshara_count, 3)

    def test_tamil_pulli_does_not_inflate_ligature_conjuncts(self):
        for word, expected_codas in (("தமிழ்", 1), ("அம்மா", 1), ("பள்ளிக்கு", 2)):
            with self.subTest(word=word):
                stats = analyze_word(word, SUPPORTED_LANGUAGES["ta"])
                self.assertEqual(stats.coda_virama_count, expected_codas)
                self.assertEqual(stats.conjunct_count, 0)

        analysis = analyze_text("அம்மா பள்ளிக்கு சென்றார். நான் மகிழ்ச்சியாக இருந்தேன்.", language="ta")
        self.assertEqual(analysis.sentence_count, 2)
        self.assertGreater(analysis.script_purity, 0.95)
        self.assertGreater(analysis.coda_virama_count, 0)

    def test_codas_make_each_preceding_light_syllable_heavy(self):
        # Orthographic syllable counts, not phonetic pronunciations.
        # The Tamil example is already used by the pulli regression above.
        cases = (
            ("ta", "பள்ளிக்கு", 3, 2, 2),
            ("ta", "கற்கல்", 2, 2, 2),
            ("ta", "காகல்", 2, 1, 2),  # long first syllable, light second + coda
            ("hi", "काकत्", 2, 1, 2),
            ("hi", "कक्\u200cपत्", 2, 2, 2),  # explicit non-ligating halant
            ("ml", "കൽപൽ", 2, 2, 2),
            ("ml", "കാൽപൽ", 2, 2, 2),
            ("ml", "അൽ", 1, 1, 1),  # independent short vowel
            ("bn", "কৎপৎ", 2, 2, 2),  # khanda ta is also a dead consonant
        )
        for lang, word, syllables, codas, heavy in cases:
            with self.subTest(lang=lang, word=word):
                result = analyze_word(word, SUPPORTED_LANGUAGES[lang])
                self.assertEqual(result.syllable_count, syllables)
                self.assertEqual(result.coda_virama_count, codas)
                self.assertEqual(result.heavy_syllable_count, heavy)

    def test_codas_do_not_count_an_already_heavy_syllable_twice(self):
        cases = (
            ("ta", "கால்கா", 2, 1, 2),  # long vowel with a coda
            ("ta", "ல்க்", 1, 2, 1),  # consecutive initial dead consonants
            ("ta", "கல்க", 2, 1, 1),  # following open syllable remains light
            ("hi", "क्\u200cत्", 1, 2, 1),
            ("ml", "കൽൾ", 1, 2, 1),  # consecutive chillus
            ("ml", "ൽ", 1, 1, 1),  # same standalone fallback as virama
            ("ml", "കംൽ", 1, 1, 1),  # already heavy by modifier
            ("ml", "ആൽ", 1, 1, 1),  # independent long vowel
            ("ml", "ൎക്കൽ", 1, 1, 1),  # dot reph / conjunct is already heavy
            ("ml", "കാൽപ", 2, 1, 1),
            ("ta", "கா", 1, 0, 1),
            ("ta", "க", 1, 0, 0),
        )
        for lang, word, syllables, codas, heavy in cases:
            with self.subTest(lang=lang, word=word):
                result = analyze_word(word, SUPPORTED_LANGUAGES[lang])
                self.assertEqual(result.syllable_count, syllables)
                self.assertEqual(result.coda_virama_count, codas)
                self.assertEqual(result.heavy_syllable_count, heavy)

    def test_unicode_paragraph_separator_and_nfc(self):
        # Ensure \u2029 (seen in pb-source files) is normalized cleanly
        text = "हिरण दौड़ रहा था।\u2029वह नाला कूद गया।"
        analysis = analyze_text(text, language="hi")
        self.assertEqual(analysis.sentence_count, 2)
        self.assertEqual(analysis.word_count, 8)

    def test_gujarati_punjabi_odia_telugu_kannada_malayalam(self):
        samples = {
            "gu": ("ગુજરાતી ભાષા સુંદર છે. આપણે પુસ્તક વાંચીએ છીએ.", "પુસ્તક", 1),
            "pa": ("ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਬਹੁਤ ਮਿੱਠੀ ਹੈ। ਪ੍ਰਗਤੀ ਅਤੇ ਸਿੱਖਿਆ ਜ਼ਰੂਰੀ ਹਨ।", "ਪ੍ਰਗਤੀ", 1),
            "or": ("ଓଡ଼ିଆ ଭାଷା ସୁନ୍ଦର ଅଟେ। ପିଲାମାନେ ବିଦ୍ୟାଳୟକୁ ଯାଆନ୍ତି।", "ବିଦ୍ୟାଳୟକୁ", 1),
            "te": ("తెలుగు భాష చాలా మధురమైనది. విద్యార్థులు పుస్తకాలు చదువుతున్నారు.", "పుస్తకాలు", 1),
            "kn": ("ಕನ್ನಡ ಭಾಷೆ ಸುಂದರವಾಗಿದೆ. ಮಕ್ಕಳು ಶಾಲೆಗೆ ಹೋಗುತ್ತಾರೆ.", "ಶಾಲೆಗೆ", 0),
            "ml": ("മലയാളം ഭാഷ സുന്ദരമാണ്. കുട്ടികൾ വിദ്യാലയത്തിൽ പോകുന്നു.", "വിദ്യാലയത്തിൽ", 1),
        }
        for lang, (sent, probe_word, min_conj) in samples.items():
            analysis = analyze_text(sent, language=lang)
            self.assertEqual(analysis.sentence_count, 2, msg=lang)
            self.assertGreater(analysis.script_purity, 0.90, msg=lang)
            w = analyze_word(probe_word, SUPPORTED_LANGUAGES[lang])
            self.assertGreaterEqual(w.conjunct_count, min_conj, msg=lang)

        # Malayalam chillu letters (ൾ, ൽ, ൻ, ർ, ൺ) count as dead-consonant codas
        chillu = analyze_word("കുട്ടികൾ", SUPPORTED_LANGUAGES["ml"])
        self.assertGreaterEqual(chillu.coda_virama_count, 1)

    def test_malayalam_dot_reph_joins_following_consonant(self):
        spec = SUPPORTED_LANGUAGES["ml"]
        metrics = (
            "akshara_count", "syllable_count", "conjunct_count",
            "coda_virama_count", "matra_count", "heavy_matra_count",
            "heavy_syllable_count",
        )
        for historical, expanded in (
            ("ൎക്ക", "ര്ക്ക"),
            ("ൎകാ", "ര്കാ"),
            ("അൎക്ക", "അര്ക്ക"),
        ):
            with self.subTest(word=historical):
                actual = analyze_word(historical, spec)
                expected = analyze_word(expanded, spec)
                self.assertEqual(actual.word, historical)
                self.assertEqual(actual.char_count, len(historical))
                for metric in metrics:
                    self.assertEqual(getattr(actual, metric), getattr(expected, metric), metric)
                self.assertEqual(actual.coda_virama_count, 0)
        self.assertEqual(analyze_word("ർ", spec).coda_virama_count, 1)
        self.assertEqual(analyze_word("ൎ", spec).coda_virama_count, 0)

    def test_indic_digits_excluded_from_word_tokens(self):
        # Gujarati / Devanagari digits alone should not become alphabetic word tokens
        res = analyze_text("૨૦૨૬ વર્ષમાં ૩ પુસ્તકો વાંચ્યા.", language="gu")
        self.assertEqual(res.word_count, 3)

    def test_unsupported_language_raises(self):
        with self.assertRaises(ValueError):
            analyze_text("hello", language="xx")

    def test_sentence_split_protects_decimals_and_abbreviations(self):
        self.assertEqual(len(split_sentences("Pi is 3.14 today. Dr. Rao came, e.g. late. Done.")), 3)
        self.assertEqual(len(split_sentences("डॉ. शर्मा आए। मूल्य 2.5% है।")), 2)

    def test_preserve_split_matches(self):
        from indicread.eval import split_sentences_preserve
        out = split_sentences_preserve("Pi is 3.14 today. Dr. Rao came!")
        self.assertEqual(out, ["Pi is 3.14 today.", "Dr. Rao came!"])


if __name__ == "__main__":
    unittest.main()
