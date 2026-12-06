"""Checks distinguish matching symbol versions from a same-SONAME mismatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from appimage_linkage import require_symbols, resolved_objects, symbol_table


def rows(*symbols):
    return "\n".join(f" {n}: 0000000000000000 0 FUNC {binding} {visibility} {index} {name}"
                     for n, (binding, visibility, index, name) in enumerate(symbols))


class AppImageLinkageTests(unittest.TestCase):
    def test_missing_exact_symbol_with_same_provider_and_version_fails(self):
        symbol = "gpgrt_add_post_log_func@GPG_ERROR_1.0"
        consumer, _ = symbol_table(rows(("GLOBAL", "DEFAULT", "UND", f"{symbol} (4)")))
        _, old_exports = symbol_table(rows(("GLOBAL", "DEFAULT", "5", "gpgrt_logging@@GPG_ERROR_1.0")))
        with self.assertRaisesRegex(ValueError, "gpgrt_add_post_log_func@GPG_ERROR_1.0"):
            require_symbols(consumer, old_exports, "libgcrypt → libgpg-error")
        _, current_exports = symbol_table(rows(("GLOBAL", "DEFAULT", "5", symbol.replace("@", "@@"))))
        self.assertEqual(require_symbols(consumer, current_exports, "new provider"), [symbol])

    def test_weak_undefined_and_nonpublic_exports_do_not_supply_a_binding(self):
        imports, exports = symbol_table(rows(
            ("WEAK", "DEFAULT", "UND", "optional_hook"),
            ("GLOBAL", "HIDDEN", "7", "internal_gl"),
            ("GLOBAL", "DEFAULT", "7", "public_gl@@DISPATCH_1"),
            ("GLOBAL", "DEFAULT", "7", "compat_gl@DISPATCH_0"),
        ))
        self.assertEqual(imports, set())
        self.assertEqual(exports, {"public_gl", "public_gl@DISPATCH_1", "compat_gl@DISPATCH_0"})

    def test_runtime_resolved_paths_cannot_be_missing_or_ambiguous(self):
        with TemporaryDirectory() as temp:
            real = Path(temp) / "provider"
            real.touch()
            result = f" libGLdispatch.so.0 => {real} (0x0001)"
            self.assertEqual(resolved_objects(result), {"libGLdispatch.so.0": real})
            for output in ("libGLdispatch.so.0 => not found", f"{result}\n{result}"):
                with self.subTest(output=output), self.assertRaises(ValueError):
                    resolved_objects(output)


if __name__ == "__main__":
    unittest.main()
