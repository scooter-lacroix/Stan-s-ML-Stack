"""Red/green fixtures for executable engine provenance and ABI evidence."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from appimage_elf import SECTION, canonical_relative, declared_isa_levels, describe, needed_symbols, number_floor, read_elf, secure_vendor_copy


class AppImageElfAuditTests(unittest.TestCase):
    def test_only_provider_needs_not_exported_versions_enter_the_floor(self):
        elf = """
Version definition section '.gnu.version_d' contains entries:
  Name: GLIBCXX_99.99  Flags: none
Version needs section '.gnu.version_r' contains entries:
  Version: 1 File: libc.so.6 Cnt: 2
  Name: GLIBC_2.9 Flags: none
  Name: GLIBC_PRIVATE Flags: none
  Version: 1 File: libstdc++.so.6 Cnt: 2
  Name: GLIBCXX_3.4.9 Flags: none
  Name: GLIBCXX_3.4.30 Flags: none
"""
        row = {"file": "example", "symbol_versions": needed_symbols(elf)}
        self.assertEqual(row["symbol_versions"]["libc.so.6"], ["GLIBC_2.9", "GLIBC_PRIVATE"])
        self.assertEqual(number_floor([row], "GLIBCXX_"), {"version": "3.4.30", "files": ["example"]})

    def test_isa_requires_a_needed_property_and_rejects_unknown_bitness(self):
        self.assertEqual(declared_isa_levels("x86 ISA used: x86-64-v3"), [])
        self.assertEqual(declared_isa_levels("x86 ISA needed: x86-64-baseline, x86-64-v2"), [1, 2])
        with self.assertRaisesRegex(ValueError, "Unknown mandatory x86 ISA property"):
            declared_isa_levels("x86 ISA needed: <unknown: 40>")

    def test_appdir_alias_cannot_escape(self):
        with TemporaryDirectory() as temp:
            enclosing = Path(temp)
            appdir = enclosing / "AppDir"
            appdir.mkdir()
            sibling = enclosing / "external"
            sibling.touch()
            link = appdir / "external-copy"
            link.symlink_to(sibling)
            with self.assertRaises(ValueError):
                canonical_relative(link, appdir)
            bundled = appdir / "internal"
            bundled.touch()
            link.unlink()
            link.symlink_to("internal")
            self.assertEqual(canonical_relative(link, appdir), "internal")

    def test_compiled_elf_matches_vendor_code_but_tampered_code_does_not(self):
        with TemporaryDirectory() as temp:
            stage = Path(temp)
            source, vendor, bundle = (stage / name for name in ("code.c", "vendor", "bundled"))
            source.write_text('const char message[] = "immutable"; int main(void) { return message[0]; }\n')
            subprocess.run(["cc", "-Wl,--build-id=sha1", str(source), "-o", str(vendor)], check=True)
            shutil.copyfile(vendor, bundle)
            elf = read_elf(bundle)
            metadata = describe(bundle, "fixture", elf)
            self.assertIn("libc.so.6", metadata["needed"])
            self.assertIsNotNone(number_floor([metadata], "GLIBC_"))
            self.assertEqual(set(secure_vendor_copy(bundle, elf, vendor)["section_sha256"]), {".text", ".rodata"})
            for line in elf.splitlines():
                section = SECTION.match(line)
                if section and section[1] == ".text":
                    with bundle.open("r+b") as stream:
                        stream.seek(int(section[2], 16))
                        value = stream.read(1)
                        stream.seek(-1, 1)
                        stream.write(bytes([value[0] ^ 1]))
                    break
            else:
                self.fail("Fixture has no executable section")
            with self.assertRaisesRegex(ValueError, "does not match the authenticated Debian engine"):
                secure_vendor_copy(bundle, read_elf(bundle), vendor)


if __name__ == "__main__":
    unittest.main()
