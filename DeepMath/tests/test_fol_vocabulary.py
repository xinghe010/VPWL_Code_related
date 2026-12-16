import unittest

from deepmath_fol_witness.build_fol_vocabulary import (
    extend_vocabulary,
    formula_symbols,
)


class FOLVocabularyTest(unittest.TestCase):
    def test_formula_symbols_exclude_annotation_metadata(self):
        statement = "fof(secret_name,conjecture,(! [X] : (p(X)=>q(f(12)))))."
        symbols = formula_symbols(statement)
        self.assertNotIn("secret_name", symbols)
        self.assertNotIn("conjecture", symbols)
        self.assertEqual(
            symbols, {"!", "X", "p", "=>", "q", "f", "12"}
        )

    def test_extension_preserves_base_ids_and_is_deterministic(self):
        base = {"<UNK>": 0, "p": 1}
        statements = {
            "b": "fof(b,axiom,q(c)).",
            "a": "fof(a,axiom,(p(c)&r(d))).",
        }
        vocabulary, symbols = extend_vocabulary(base, statements)
        self.assertEqual(vocabulary["<UNK>"], 0)
        self.assertEqual(vocabulary["p"], 1)
        self.assertEqual(symbols, {"p", "q", "r", "c", "d", "&"})
        self.assertEqual(
            [name for name, _ in sorted(vocabulary.items(), key=lambda x: x[1])],
            ["<UNK>", "p", "&", "c", "d", "q", "r"],
        )


if __name__ == "__main__":
    unittest.main()
