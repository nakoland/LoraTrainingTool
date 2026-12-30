"""캡션 셔플 시험. my_moss에서 ../venv/Scripts/python.exe -B -m unittest discover -s tests 로 실행."""
import unittest

import moss_prior
import moss_shuffle as S

STYLE, KEEP = ["st style"], ["ari"]
TEXT = "ari holds a cup, then smiles."


def both(caption, count=12):
    return {
        "epoch": S.combine_variants([caption], KEEP, count, style=STYLE, by_epoch=True, image="a.png"),
        "fixed": S.combine_variants([caption], KEEP, count, style=STYLE),
    }


class CaptionShuffle(unittest.TestCase):
    def test_sentence_stays_last_while_tags_shuffle(self):
        for end in (",", ""):
            caption = f"a, st_style, b, ari, c, d{end}\n{TEXT}"
            for mode, variants in both(caption).items():
                with self.subTest(mode=mode, end=end):
                    self.assertEqual(len(variants), 12)
                    self.assertEqual(len(set(variants)), 12)
                    for v in variants:
                        head, tail = v.split("\n", 1)
                        self.assertEqual(tail, TEXT)
                        self.assertTrue(head.startswith("st_style, ari, "))
                        self.assertEqual(head.endswith(","), bool(end))
                        self.assertEqual(sorted(S.split_tags(head)), ["a", "ari", "b", "c", "d", "st_style"])
            self.assertEqual(S.epoch_variant_count(caption, KEEP, STYLE, ","), 24)

    def test_text_without_tag_line_is_unchanged(self):
        for caption in ("A girl stands, smiling.\nShe waves, too.", "", "  "):
            for mode, variants in both(caption).items():
                with self.subTest(mode=mode, caption=caption):
                    self.assertEqual(variants, [caption])
            self.assertEqual(S.epoch_variant_count(caption, KEEP, STYLE, ","), 1)

    def test_punctuation_tag_is_not_a_sentence(self):
        for variants in both(f"ari, a, b, c, ...\n{TEXT}").values():
            self.assertEqual(len(variants), 12)

    def test_drop_tag_next_to_sentence(self):
        self.assertEqual(moss_prior.strip_caption(f"a, censored\n{TEXT}", {"censored"}), f"a\n{TEXT}")
        self.assertEqual(moss_prior.strip_caption("a, censored, b", {"censored"}), "a, b")
        self.assertIsNone(moss_prior.strip_caption(f"a, b\n{TEXT}", {"censored"}))


if __name__ == "__main__":
    unittest.main()
