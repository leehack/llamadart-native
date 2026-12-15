"""Exercise the real common logger in a child, including fatal cache-open errors."""

from pathlib import Path
import subprocess
import sys
import tempfile


def check(executable: str, scenario: str, scratch: Path) -> None:
    static_path = scratch / "n339-private-static.cache"
    dynamic_path = scratch / "n339-private-dynamic.cache"
    returncode = 0

    if scenario == "unset":
        paths = ("", "")
        expected = ["cache_static=none, cache_dynamic=none"]
    else:
        paths = (str(static_path), str(dynamic_path))
        expected = [
            "cache_static=<ngram-cache-path>, cache_dynamic=<ngram-cache-path>",
        ]
        if scenario != "missing-static":
            static_path.touch()

        if scenario == "missing-dynamic":
            expected += [
                "dynamic lookup cache file does not exist: <ngram-cache-path>, starting with empty cache",
                "saving dynamic lookup cache at <ngram-cache-path>",
            ]
        elif scenario == "missing-static":
            returncode = 101
            expected += [
                "failed to open static lookup cache: <ngram-cache-path>",
                "Couldn't read static lookup cache",
            ]
        elif scenario == "unreadable-dynamic":
            # A symlink loop makes both the open and the existence check fail.
            dynamic_path.symlink_to(dynamic_path.name)
            returncode = 101
            expected += [
                "failed to open dynamic lookup cache: <ngram-cache-path>",
                "Couldn't read dynamic lookup cache",
            ]
        else:
            raise ValueError(scenario)

    result = subprocess.run(
        [executable, "--ngram-cache-log", *paths], capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == returncode, (result.returncode, output)
    if scenario == "missing-dynamic":
        assert dynamic_path.is_file(), "The cache was not saved to the requested path"

    private_parts = (scratch.name, static_path.name, dynamic_path.name)
    leaked = [line for line in output.splitlines()
              if any(part in line for part in private_parts)]
    assert not leaked, f"Cache paths leaked:\n" + "\n".join(leaked)
    missing = [line for line in expected if line not in output]
    assert not missing, f"Missing diagnostics {missing!r}:\n{output}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="n339-") as directory:
        check(sys.argv[1], sys.argv[2], Path(directory))
