use super::*;
use std::{io::Write, os::unix::process::CommandExt, process::Command};

const FILE: &str = "libowned-audit-fixture.so.1.0";
const SONAME: &str = "libowned-audit-fixture.so.1";
const LINK: &str = "libowned-audit-fixture.so";

fn checked(mut cc: Command) {
    let result = cc.output().expect("build tiny native ELF QA fixture");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn library(root: &Path, answer: u8) {
    let lib = root.join("lib");
    fs::create_dir_all(&lib).unwrap();
    let c = root.join("library.c");
    fs::write(&c, format!("int answer(void) {{ return {answer}; }}")).unwrap();
    let mut cc = Command::new("cc");
    cc.args([
        "-shared",
        "-fPIC",
        "-Wl,-soname,libowned-audit-fixture.so.1",
        "-o",
    ])
    .arg(lib.join(FILE))
    .arg(c);
    checked(cc);
}

fn executable(root: &Path) -> PathBuf {
    let bin = root.join("bin");
    fs::create_dir(&bin).unwrap();
    let elf = bin.join("fixture");
    let c = root.join("program.c");
    // Each tested fd belongs only to the app. The exact child must not
    // inherit it. The only test output is the integer from the loaded DSO.
    fs::write(
        &c,
        br#"
        #include <errno.h>
        #include <fcntl.h>
        #include <stdio.h>
        #include <stdlib.h>
        extern int answer(void);
        int main(int argc, char **argv) {
            for (int i = 1; i < argc; i++) {
                if (fcntl(atoi(argv[i]), F_GETFD) != -1 || errno != EBADF) return 2;
            }
            printf("%d\n", answer());
            return 0;
        }
    "#,
    )
    .unwrap();
    let mut cc = Command::new("cc");
    cc.args(["-Wl,--enable-new-dtags,-rpath,$ORIGIN/../lib", "-o"])
        .arg(&elf)
        .arg(c)
        .arg(root.join("lib").join(FILE));
    checked(cc);
    elf
}

fn run(loader: &Loader, checks: Checks, fds: &[i32]) -> io::Result<std::process::Output> {
    let mut command = Command::new(loader.executable());
    command
        .env_clear()
        .env("LD_LIBRARY_PATH", loader.libraries())
        .current_dir(loader.directory())
        .args(fds.iter().map(i32::to_string));
    // Same production pre-exec admission. Only known fixture paths are
    // inspected and no process settings or permissions are changed.
    unsafe { command.pre_exec(move || checks.verify_in_child()) };
    command.output()
}

#[test]
fn renamed_generation_uses_old_dso_without_inherited_fds_and_cleans_aliases() {
    let root = tempfile::tempdir().unwrap();
    let generation = root.path().join("generation");
    library(&generation, 41);
    let exe = PinnedFile::fixture(File::open(executable(&generation)).unwrap());
    let verified = PinnedFile::fixture(File::open(generation.join("lib").join(FILE)).unwrap());
    let fds = [exe.file.as_raw_fd(), verified.file.as_raw_fd()];
    let libraries = [(FILE, verified)];
    let links = [(SONAME, FILE), (LINK, SONAME)];
    let (loader, checks) = Loader::new(&exe, &libraries, &links).unwrap();
    let alias_root = loader.directory().to_owned();
    assert_eq!(
        alias_root.metadata().unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::read_link(loader.libraries().join(LINK)).unwrap(),
        Path::new(SONAME)
    );
    assert_eq!(
        fs::read_link(loader.libraries().join(SONAME)).unwrap(),
        Path::new(FILE)
    );

    let retired = root.path().join("retired");
    fs::rename(&generation, &retired).unwrap();
    library(&generation, 99);
    let receipt = run(&loader, checks, &fds).expect("launch real ELF and normal dynamic loader");
    assert!(receipt.status.success(), "{:?}", receipt);
    assert_eq!(receipt.stdout, b"41\n");
    assert!(receipt.stderr.is_empty());
    drop(loader);
    assert!(!alias_root.exists());
    assert!(
        retired.join("lib").join(FILE).is_file() && generation.join("lib").join(FILE).is_file()
    );
}

#[test]
fn observed_in_place_library_change_is_refused_before_the_elf_starts() {
    let root = tempfile::tempdir().unwrap();
    library(root.path(), 41);
    let path = root.path().join("lib").join(FILE);
    let file = PinnedFile::fixture(File::open(&path).unwrap());
    let exe = PinnedFile::fixture(File::open("/bin/true").unwrap());
    let libs = [(FILE, file)];
    let (loader, checks) = Loader::new(&exe, &libs, &[(SONAME, FILE)]).unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(b"benign changed fixture")
        .unwrap();
    assert_eq!(
        run(&loader, checks, &[]).unwrap_err().raw_os_error(),
        Some(libc::ESTALE)
    );
}

#[test]
fn a_new_hard_link_is_rejected_by_the_actual_child_before_exec() {
    let root = tempfile::tempdir().unwrap();
    library(root.path(), 41);
    let path = root.path().join("lib").join(FILE);
    let held = PinnedFile::fixture(File::open(&path).unwrap());
    let approved = held.stamp;
    let exe = PinnedFile::fixture(File::open("/bin/true").unwrap());
    // Production retains RuntimeFiles for the worker's full lifetime. Do
    // the same: a temporary slice drops its fd before the pre-exec check.
    let libraries = [(FILE, held)];
    let (loader, checks) = Loader::new(&exe, &libraries, &[(SONAME, FILE)]).unwrap();
    assert_eq!(
        fs::metadata(loader.libraries().join(FILE)).unwrap().ino(),
        approved.ino
    );
    fs::hard_link(&path, root.path().join("another-name")).unwrap();
    let current = Stamp::new(&fs::metadata(&path).unwrap());
    assert_eq!((approved.links, current.links), (1, 2));
    assert_eq!(
        run(&loader, checks, &[]).unwrap_err().raw_os_error(),
        Some(libc::ESTALE)
    );
}

#[test]
fn unavailable_alias_never_starts_the_elf_or_uses_a_fallback() {
    let exe = PinnedFile::fixture(File::open("/bin/true").unwrap());
    let (loader, checks) = Loader::new(&exe, &[], &[]).unwrap();
    fs::remove_file(loader.executable()).unwrap();
    assert_eq!(
        run(&loader, checks, &[]).unwrap_err().raw_os_error(),
        // Here the private alias is also argv[0]; the child check runs first.
        Some(libc::EACCES)
    );
}
