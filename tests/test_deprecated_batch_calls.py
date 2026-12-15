import re
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = "src/llama_dart_wrapper.cpp"
PASS_THROUGHS = {"llama_decode": "llama_dart_decode", "llama_encode": "llama_dart_encode"}
QUOTED_OR_COMMENT = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/"
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
)
SOURCE_EVENT = re.compile(
    r"\b(?P<wrapper>llama_dart_decode|llama_dart_encode)\s*\([^;{}]*\)\s*\{"
    r"|\b(?P<call>llama_decode|llama_encode|llama_batch_init|llama_batch_free|"
    r"llama_batch_get_one)\s*\("
    r"|(?P<brace>[{}])",
    re.MULTILINE,
)


def batch_calls(source):
    source = QUOTED_OR_COMMENT.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source)
    wrapper = None
    depth = 0
    for match in SOURCE_EVENT.finditer(source):
        if match["wrapper"]:
            wrapper = match["wrapper"]
            depth = 1
        elif match["brace"] and wrapper:
            depth += 1 if match["brace"] == "{" else -1
            if depth == 0:
                wrapper = None
        elif match["call"]:
            yield match["call"], wrapper, source.count("\n", 0, match.start()) + 1


def function_body(source, name):
    match = re.search(r"\b" + name + r"\s*\([^;{}]*\)\s*\{", source)
    assert match, name
    depth = 1
    for end in range(match.end(), len(source)):
        depth += {"{": 1, "}": -1}.get(source[end], 0)
        if depth == 0:
            return source[match.end():end]
    raise AssertionError(name)


class DeprecatedBatchCallsTests(unittest.TestCase):
    def test_only_public_pass_throughs_call_deprecated_api(self):
        pass_throughs = Counter()
        unexpected = []
        for path in sorted((ROOT / "src").rglob("*")):
            if path.suffix not in {".h", ".c", ".cpp"}:
                continue
            relative = path.relative_to(ROOT).as_posix()
            for call, wrapper, line in batch_calls(path.read_text(encoding="utf-8")):
                if (
                    call in PASS_THROUGHS
                    and relative == WRAPPER
                    and wrapper == PASS_THROUGHS[call]
                ):
                    pass_throughs[call] += 1
                    continue
                unexpected.append(f"{relative}:{line}: {call}")

        self.assertEqual(unexpected, [])
        self.assertEqual(pass_throughs, Counter({call: 1 for call in PASS_THROUGHS}))

    def test_pass_throughs_convert_token_batches_in_their_own_process_type(self):
        source = QUOTED_OR_COMMENT.sub(
            lambda match: re.sub(r"[^\n]", " ", match[0]),
            (ROOT / WRAPPER).read_text(encoding="utf-8"),
        )
        for name, process_type in (
            ("llama_dart_decode", "LLAMA_PROCESS_TYPE_DECODE"),
            ("llama_dart_encode", "LLAMA_PROCESS_TYPE_ENCODE"),
        ):
            body = function_body(source, name)
            self.assertRegex(body, r"llama_dart_is_token_batch\(\s*batch\s*\)", name)
            self.assertRegex(
                body,
                r"llama_dart_evaluate_token_batch\(\s*ctx,\s*batch,\s*" + process_type + r"\s*\)",
                name,
            )
        self.assertRegex(
            function_body(source, "llama_dart_evaluate_token_batch"),
            r"llama_dart_process_token_batch\(\s*ctx,\s*batch,\s*type,\s*rejection\s*\)",
        )

    def test_extended_batch_probe_macro_is_retired(self):
        sources = [*(ROOT / "src").rglob("*"), *(ROOT / "tests").glob("*.cpp")]
        stale = [
            f"{path.relative_to(ROOT).as_posix()}:{number}"
            for path in sorted(sources)
            if path.suffix in {".h", ".c", ".cpp"}
            for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if "LLAMADART_HAS_BATCH_EXT" in text
        ]

        self.assertEqual(stale, [])

    def test_calls_in_strings_and_comments_are_ignored(self):
        source = """\
// llama_encode(ctx, batch);
llama_dart_encode(ctx, batch);
const char *text = "llama_decode(ctx, batch)";
llama_encode
    (ctx, batch);
"""
        self.assertEqual(list(batch_calls(source)), [("llama_encode", None, 4)])


if __name__ == "__main__":
    unittest.main()
