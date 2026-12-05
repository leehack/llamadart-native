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
    r"^[ \t]*#[ \t]*(?P<directive>if|ifdef|ifndef|elif|else|endif)\b"
    r"(?P<condition>[^\n]*)"
    r"|\b(?P<wrapper>llama_dart_decode|llama_dart_encode)\s*\([^;{}]*\)\s*\{"
    r"|\b(?P<call>llama_decode|llama_encode|llama_batch_init|llama_batch_free|"
    r"llama_batch_get_one)\s*\("
    r"|(?P<brace>[{}])",
    re.MULTILINE,
)


def batch_calls(source):
    source = QUOTED_OR_COMMENT.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source)
    conditions = []
    wrapper = None
    depth = 0
    for match in SOURCE_EVENT.finditer(source):
        directive = match["directive"]
        if directive in ("if", "ifdef", "ifndef"):
            condition = re.sub(r"[\s()]", "", match["condition"])
            # The numeric feature macro is defined even on older headers.
            conditions.append((directive == "if" and condition == "LLAMADART_HAS_BATCH_EXT", False))
        elif directive in ("elif", "else"):
            batch_ext, _ = conditions[-1]
            conditions[-1] = (batch_ext, directive == "else")
        elif directive == "endif":
            conditions.pop()
        elif match["wrapper"]:
            wrapper = match["wrapper"]
            depth = 1
        elif match["brace"] and wrapper:
            depth += 1 if match["brace"] == "{" else -1
            if depth == 0:
                wrapper = None
        elif match["call"]:
            legacy = any(batch_ext and is_else for batch_ext, is_else in conditions)
            yield match["call"], wrapper, legacy, source.count("\n", 0, match.start()) + 1


class DeprecatedBatchCallsTests(unittest.TestCase):
    def test_only_public_pass_throughs_and_legacy_fallback_call_deprecated_api(self):
        pass_throughs = Counter()
        unexpected = []
        for path in sorted((ROOT / "src").rglob("*")):
            if path.suffix not in {".h", ".c", ".cpp"}:
                continue
            relative = path.relative_to(ROOT).as_posix()
            for call, wrapper, legacy, line in batch_calls(path.read_text(encoding="utf-8")):
                if call in PASS_THROUGHS:
                    if legacy:
                        continue
                    if relative == WRAPPER and wrapper == PASS_THROUGHS[call]:
                        pass_throughs[call] += 1
                        continue
                unexpected.append(f"{relative}:{line}: {call}")

        self.assertEqual(unexpected, [])
        self.assertEqual(pass_throughs, Counter({call: 1 for call in PASS_THROUGHS}))

    def test_feature_else_is_distinct_from_nested_else_and_elif(self):
        source = """\
#if LLAMADART_HAS_BATCH_EXT
#ifdef OTHER
#else
llama_decode(ctx, batch);
#endif
#elif OTHER
llama_decode(ctx, batch);
#else
#ifndef OTHER
llama_decode(ctx, batch);
#endif
#endif
// llama_encode(ctx, batch);
llama_dart_encode(ctx, batch);
llama_encode
    (ctx, batch);
"""
        self.assertEqual(
            list(batch_calls(source)),
            [("llama_decode", None, False, 4), ("llama_decode", None, False, 7),
             ("llama_decode", None, True, 10), ("llama_encode", None, False, 15)],
        )


if __name__ == "__main__":
    unittest.main()
