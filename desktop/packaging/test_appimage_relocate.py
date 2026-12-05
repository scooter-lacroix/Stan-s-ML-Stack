from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from appimage_elf import (
    VENDOR_WEBKIT_HELPER_DIR, read_elf, relocate_webkit_rodata, section_location,
)
from appimage_relocate import verify_runtime


class AppImageConfinementTests(unittest.TestCase):
    def test_only_resource_directory_can_change(self):
        stock = (
            b"/usr/bin/bwrap\0/usr/bin/xdg-dbus-proxy\0/usr/lib\0/usr/share\0"
            b"/usr/local/lib\0/usr/lib64\0"
        )
        literal = ("/" + VENDOR_WEBKIT_HELPER_DIR).encode() + b"\0"
        stock_tail = literal[:-1] + b"/injected-bundle/\0"
        data = stock + literal + stock_tail
        actual = relocate_webkit_rodata(data)
        self.assertEqual(len(actual), len(data))
        self.assertEqual(actual, stock + b"./webkit-processes\0".ljust(len(literal), b"\0") + stock_tail)
        for malformed in (data + literal, stock + stock_tail, data.replace(b"/usr/bin/bwrap", b"././/bin/bwrap")):
            self.assertRaises(ValueError, relocate_webkit_rodata, malformed)

    def test_repacker_can_only_update_the_declared_runtime_digest(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "fixture.c"
            before = root / "before"
            after = root / "after"
            raw.write_text('unsigned char digest[16] __attribute__((section(".digest_md5"))) = {1};'
                           ' int main(void) { return digest[0]; }\n')
            subprocess.run(["cc", str(raw), "-o", str(before)], check=True)
            original = before.read_bytes()
            start, width = section_location(read_elf(before), ".digest_md5")
            self.assertEqual(width, 16)
            repacked = bytearray(original)
            repacked[start:start + width] = bytes(range(width))
            after.write_bytes(repacked)
            verify_runtime(before, after, len(original))
            repacked[start - 1] ^= 1
            after.write_bytes(repacked)
            self.assertRaisesRegex(ValueError, "outside standard digest metadata",
                                   verify_runtime, before, after, len(original))


if __name__ == "__main__":
    unittest.main()
