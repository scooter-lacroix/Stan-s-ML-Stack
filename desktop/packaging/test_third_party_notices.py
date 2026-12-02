"""Evidence fixtures for the Debian source-and-notices sidecar."""
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from third_party_notices import (COMMON, DOCS, ENGINE_LAYERS, collect, installed_packages,
                                 remaining_elf_owners, sha256, write_archive)


class NoticesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.write("preview.AppImage", b"candidate payload")
        self.appdir = self.root / "bundle"
        self.builder = self.root / "builder"
        self.gtk_app = "usr/lib/libgtk-3.so.0"
        self.gtk_vendor = self.write("builder/usr/lib/x86_64-linux-gnu/libgtk-3.so.0", b"gtk builder")
        self.write("bundle/" + self.gtk_app, b"gtk relocated by bundle tool")
        self.write("bundle/usr/lib/unattributed.so", b"unattributed")
        self.write("bundle/usr/share/doc/vendor-only/copyright", b"unmapped vendor notice")
        for stage in ("builder", "bundle"):
            self.write(f"{stage}/{COMMON}/LGPL-2.1", b"example Debian common-license text")
            (self.root / stage / COMMON / "LGPL").symlink_to("LGPL-2.1")
        self.abi = {
            "schema": 1,
            "appimage_sha256": sha256(self.image),
            "source_security_suite": "Debian trixie-security",
            "engine_package_version": "2.54.3-1~deb13u1",
            "engine": {},
            "objects": [{"file": name} for name in ("$AppImage launcher", self.gtk_app,
                                                   "usr/lib/unattributed.so")],
        }
        self.packages = {}
        for filename, package in ENGINE_LAYERS.items():
            canonical = "usr/lib/vendor/" + filename
            app_path = "usr/lib/" + filename
            file = self.write("bundle/" + canonical, b"attested by separate ABI tool")
            (self.appdir / app_path).symlink_to(file.relative_to(self.appdir / "usr/lib"))
            self.abi["engine"][filename] = {"file": app_path, "payload_sha256": sha256(file)}
            self.abi["objects"].append({"file": canonical})
            self.package(package, "webkit2gtk", self.abi["engine_package_version"])
        self.package("libgtk-3-0t64", "gtk+3.0", "1:3.24.49-3+b2", "1:3.24.49-3")
        self.notice = self.write("bundle/usr/share/doc/libgtk-3-0t64/copyright",
                                 b"same-build vendor notice, libgtk-3-0t64")

    def write(self, path, data):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        return file

    def package(self, name, source, binary_version, source_version=None):
        self.packages[name] = {
            "package": name,
            "qualified_package": name + ":amd64",
            "architecture": "amd64",
            "binary_version": binary_version,
            "source_package": source,
            "source_version": source_version or binary_version,
        }
        self.write(f"builder/{DOCS}/{name}/copyright", f"same-build vendor notice, {name}".encode("utf-8"))

    def collect(self, list_files=None, id_for_file=None):
        def default_files(package):
            return (self.gtk_vendor,) if package == "libgtk-3-0t64:amd64" else ()
        with patch("third_party_notices.build_id", side_effect=lambda path:
                   id_for_file(path) if id_for_file else "ccccbbaaaa"):
            return collect(self.image, self.appdir, self.abi, self.packages, self.builder,
                           list_files or default_files)

    def test_generates_byte_identical_archive_from_same_inputs(self):
        files = self.collect()
        out1, out2 = self.root / "1.tar.gz", self.root / "2.tar.gz"
        write_archive(out1, files)
        write_archive(out2, dict(reversed(list(files.items()))))
        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        with tarfile.open(out1) as archive:
            names = archive.getnames()
            self.assertEqual(names, sorted(files))
            self.assertTrue(all(item.isfile() and item.mtime == item.uid == item.gid == 0
                                for item in archive.getmembers()))
            self.assertEqual(archive.extractfile(COMMON.as_posix() + "/LGPL").read(),
                             b"example Debian common-license text")

        manifest = json.loads(files["manifest.json"])
        self.assertEqual(manifest["appimage_sha256"], sha256(self.image))
        self.assertEqual(manifest["unattributed_elf_objects"], ["$AppImage launcher", "usr/lib/unattributed.so"])
        self.assertEqual(manifest["unmatched_notice_paths"], ["usr/share/doc/vendor-only/copyright"])
        gtk = next(item for item in manifest["packages"] if item["package"] == "libgtk-3-0t64")
        self.assertEqual(gtk["known_elf_payload_paths"], [self.gtk_app])
        self.assertEqual(gtk["source_package"], "gtk+3.0")
        self.assertEqual(gtk["binary_version"], "1:3.24.49-3+b2")
        self.assertEqual(gtk["source_version_lookup"],
                         "https://snapshot.debian.org/package/gtk%2B3.0/1%3A3.24.49-3/")
        self.assertEqual(gtk["copyright_sha256"], sha256(self.notice))
        engine = next(item for item in manifest["packages"] if item["package"] == "libwebkit2gtk-4.1-0")
        self.assertIn("usr/lib/WebKitGPUProcess", engine["known_elf_payload_paths"])
        self.assertIn(engine["copyright_file"], files)

    def test_same_basename_without_matching_build_id_is_not_attributed(self):
        files = self.collect(id_for_file=lambda path: "wrong-id" if path == self.gtk_vendor else "right-id")
        manifest = json.loads(files["manifest.json"])
        self.assertIn(self.gtk_app, manifest["unattributed_elf_objects"])
        gtk = next(item for item in manifest["packages"] if item["package"] == "libgtk-3-0t64")
        self.assertEqual(gtk["known_elf_payload_paths"], [])

    @unittest.skipUnless(shutil.which("readelf") and Path("/bin/ls").is_file(),
                         "requires readelf and a native /bin/ls")
    def test_matches_real_elf_build_ids_only_when_owner_unique(self):
        shutil.copyfile("/bin/ls", self.gtk_vendor)
        shutil.copyfile("/bin/ls", self.appdir / self.gtk_app)
        self.package("other-provider", "different-source", "1")
        packages = ("libgtk-3-0t64", "other-provider")
        owners = remaining_elf_owners(self.appdir, {self.gtk_app}, set(packages[:1]), self.packages,
                                       lambda _package: (self.gtk_vendor,))
        self.assertEqual(owners, {self.gtk_app: packages[0]})
        ambiguous = remaining_elf_owners(self.appdir, {self.gtk_app}, set(packages), self.packages,
                                          lambda _package: (self.gtk_vendor,))
        self.assertEqual(ambiguous, {})

    def test_fails_closed_for_wrong_appimage_or_changed_engine(self):
        self.image.write_bytes(b"unrelated artifact")
        with self.assertRaisesRegex(ValueError, "does not identify this AppImage"):
            self.collect()
        self.abi["appimage_sha256"] = sha256(self.image)
        self.packages["libwebkit2gtk-4.1-0"]["binary_version"] = "different"
        with self.assertRaisesRegex(ValueError, "engine changed after ABI audit"):
            self.collect()
        self.packages["libwebkit2gtk-4.1-0"]["binary_version"] = self.abi["engine_package_version"]
        (self.appdir / "usr/lib/vendor/WebKitGPUProcess").write_bytes(b"wrong payload")
        with self.assertRaisesRegex(ValueError, "Engine payload does not match"):
            self.collect()

    def test_fails_closed_for_changed_or_escaping_notices(self):
        self.notice.write_bytes(b"unexpected vendor text")
        with self.assertRaisesRegex(ValueError, "copyright do not agree"):
            self.collect()
        self.notice.unlink()
        self.notice.symlink_to(self.builder / DOCS / "libgtk-3-0t64" / "copyright")
        with self.assertRaisesRegex(ValueError, "Not a regular file within"):
            self.collect()

    def test_rejects_missing_or_changed_embedded_common_license(self):
        license = self.appdir / COMMON / "LGPL-2.1"
        license.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "common-license text do not agree"):
            self.collect()
        license.unlink()
        with self.assertRaises(FileNotFoundError):
            self.collect()

    def test_dpkg_status_distinguishes_binary_and_source_revisions(self):
        lines = ("config-files\told\told\tamd64\t1\told\t1\n"
                 "installed\tlibgtk-3-0t64\tlibgtk-3-0t64:amd64\tamd64\t1+b2\tgtk+3.0\t1\n")
        with patch("third_party_notices.run", return_value=lines) as query:
            packages = installed_packages()
        self.assertEqual(set(packages), {"libgtk-3-0t64"})
        self.assertEqual(packages["libgtk-3-0t64"]["binary_version"], "1+b2")
        self.assertEqual(packages["libgtk-3-0t64"]["source_version"], "1")
        self.assertIn("${source:Version}", query.call_args.args[-1])


if __name__ == "__main__":
    unittest.main()
