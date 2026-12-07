import unittest

from mathwriting_rl.polish_suggestions import suggest_from_candidates


class PolishingSuggestionTests(unittest.TestCase):
    def test_two_edits_are_independently_applicable_at_unicode_offsets(self):
        source = "  We now now visit vertex 🌲. The queue is empty. We then then stop.\n"
        edited = "We now visit vertex 🌲. The queue is empty. We then stop."
        changes = suggest_from_candidates(source, [edited])["suggestions"]
        self.assertEqual(len(changes), 2)
        self.assertLessEqual(changes[0]["end"], changes[1]["start"])
        result = source
        for change in reversed(changes):
            start, end = change["start"], change["end"]
            self.assertEqual(source[start:end], change["original"])
            result = result[:start] + change["replacement"] + result[end:]
        self.assertEqual(result, "  " + edited + "\n")

    def test_prose_around_locked_spans_can_change(self):
        source = r"We now now bound $a. b$ using \citep[Sec. 2]{author}."
        edit = source.replace("now now", "now")
        changes = suggest_from_candidates(source, [edit])["suggestions"]
        self.assertEqual(changes[0]["replacement"], edit)
        for bad in ("$a. c$", "$a. b$$c$", "$a. b"):
            with self.subTest(bad=bad):
                self.assertFalse(suggest_from_candidates(source, [edit.replace("$a. b$", bad)])["suggestions"])
        self.assertFalse(suggest_from_candidates(source, [edit.replace("{author}", "{someone}")])["suggestions"])

    def test_mathematical_and_tex_changes_are_filtered(self):
        for source, edit in [
            ("The algorithm runs in expected polynomial time.", "The algorithm runs in polynomial time."),
            ("The graph has at most two edges.", "The graph has at least two edges."),
            ("Suppose α < β. The result follows.", "Suppose α > β. The result follows."),
            ("Let n denote the sample size.", "Let m denote the sample size."),
            ("The operator x − y is linear.", "The operator x + y is linear."),
            (r"We use \Bound{size} here.", r"We use \bound{size} here."),
            (r"We use \Bound[lower]{size}.", r"We use \Bound[upper]{size}."),
            (r"We use \input{graphs/one} here.", r"We use \input{graphs/two} here."),
            ("Proceed as follows. % unfinished lemma\nReturn the graph.",
             "Proceed as follows. unfinished lemma\nReturn the graph."),
            ("We visit vertices. We terminate at the root.", "We visit vertices."),
            ("We can traverse the graph.", "Revised paragraph: We can traverse the graph."),
            ("We can traverse the graph.", "We can traverse the"),
            ("We can traverse the graph.", "We can can can can traverse the graph."),
        ]:
            with self.subTest(edit=edit):
                self.assertEqual(suggest_from_candidates(source, [edit])["suggestions"], [])

    def test_dependent_changes_are_reviewed_together(self):
        source = "We call the procedure Alg. We invoke Alg on the graph."
        edit = "We call the procedure Search. We invoke Search on the graph."
        changes = suggest_from_candidates(source, [edit])["suggestions"]
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["replacement"], edit)

    def test_copy_whitespace_or_absent_response_offers_no_edit(self):
        source = "The graph is connected."
        for raw in [[], [""], [source], [" The  graph is connected. "]]:
            with self.subTest(raw=raw):
                self.assertEqual(suggest_from_candidates(source, raw)["suggestions"], [])
        valid = source.replace("The graph", "This graph")
        self.assertEqual(
            suggest_from_candidates(source, ["The graph is disconnected.", valid])["suggestions"][0]["replacement"],
            valid,
        )
