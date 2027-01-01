import struct


def android_note(release=b"r29", build_number=b"14206865"):
    return struct.pack("<III8sI64s64s", 8, 132, 1, b"Android", 28, release, build_number)


def note_dump(note):
    return "\n".join(
        f"  0x{offset:08x} " + " ".join(
            note[word:word + 4].hex() for word in range(offset, min(offset + 16, len(note)), 4)
        )
        for offset in range(0, len(note), 16)
    )
