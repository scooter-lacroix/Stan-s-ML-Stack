use std::path::{Path, PathBuf};

    #[cfg(target_os = "linux")]
    fn compile_linkage_fixture(
        root: &Path,
        binary_name: &str,
        libraries: &[(&str, &str)],
        linked_sonames: &[&str],
        installed_sonames: &[&str],
    ) -> PathBuf {
        use std::process::Command;

        let bin_dir = root.join("bin");
        let lib_dir = root.join("lib");
        let build_dir = root.join("build-libs");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&lib_dir).unwrap();
        std::fs::create_dir_all(&build_dir).unwrap();

        for (soname, body) in libraries {
            let source = root.join(format!("{soname}.c"));
            let output = build_dir.join(soname);
            std::fs::write(&source, body).unwrap();
            let status = Command::new("cc")
                .args(["-shared", "-fPIC"])
                .arg(&source)
                .arg(format!("-Wl,-soname,{soname}"))
                .arg("-o")
                .arg(&output)
                .status()
                .expect("Linux linkage fixture requires a C compiler");
            assert!(status.success(), "failed to build {soname}");
            if installed_sonames.contains(soname) {
                std::fs::copy(&output, lib_dir.join(soname)).unwrap();
            }
        }

        let main_source = root.join("main.c");
        std::fs::write(&main_source, "int main(void) { return 0; }\n").unwrap();
        let mut command = Command::new("cc");
        command.arg(&main_source).arg("-o").arg(bin_dir.join(binary_name));
        for soname in linked_sonames {
            command
                .arg("-L")
                .arg(&build_dir)
                .arg("-Wl,--no-as-needed")
                .arg(format!("-l:{soname}"));
        }
        let status = command
            .status()
            .expect("Linux linkage fixture requires a C compiler");
        assert!(status.success(), "failed to link {binary_name}");
        bin_dir.join(binary_name)
    }

    #[cfg(target_os = "linux")]
    fn prepare_linkage_home(home: &Path) {
        let env_file = home.join(".mlstack_env");
        std::fs::create_dir_all(home).unwrap();
        std::fs::write(env_file, "# isolated fixture environment\n").unwrap();
    }

    #[cfg(target_os = "linux")]
    fn assert_ldd_succeeds_with_unresolved(binary: &Path, search_path: &Path, soname: &str) {
        use std::process::Command;

        let output = Command::new("ldd")
            .arg(binary)
            .env("LD_LIBRARY_PATH", search_path)
            .output()
            .expect("Linux linkage fixture requires ldd");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "fixture must prove ldd can exit successfully with missing deps: {stdout}"
        );
        assert!(
            stdout.contains(soname) && stdout.contains("not found"),
            "fixture ldd output did not show unresolved {soname}: {stdout}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_rejects_zero_exit_ldd_with_unresolved_hip_soname() {
        const MISSING_HIP: &str = "libfixture-amdhip64-missing-99.so.0";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0001");
        prepare_linkage_home(&home);

        // Link against a real ELF DSO, then leave that unique HIP-named SONAME
        // out of the generation. glibc ldd prints not found and still exits 0.
        let binary = compile_linkage_fixture(
            &prefix,
            "llama-server",
            &[(MISSING_HIP, "int fixture_hip(void) { return 0; }\n")],
            &[MISSING_HIP],
            &[],
        );
        assert_ldd_succeeds_with_unresolved(&binary, &prefix.join("lib"), MISSING_HIP);

        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect_err("unresolved HIP SONAME must not establish ROCm readiness");
        assert!(
            error.contains(MISSING_HIP) || error.contains("not found") || error.contains("unresolved"),
            "diagnostic should identify the unresolved dependency: {error}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_accepts_resolved_synthetic_amdhip_provider_without_gpu() {
        const AMDHIP: &str = "libamdhip64.so.7";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0002");
        prepare_linkage_home(&home);

        let binary = compile_linkage_fixture(
            &prefix,
            "llama-server",
            &[(AMDHIP, "int fixture_hip(void) { return 0; }\n")],
            &[AMDHIP],
            &[AMDHIP],
        );
        super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect("a fully resolved HIP provider should pass without requiring GPU hardware");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_rejects_other_unresolved_dependency_even_with_hip() {
        const AMDHIP: &str = "libamdhip64.so.7";
        const MISSING: &str = "libfixture-required-missing-99.so.0";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0003");
        prepare_linkage_home(&home);

        let binary = compile_linkage_fixture(
            &prefix,
            "llama-server",
            &[
                (AMDHIP, "int fixture_hip(void) { return 0; }\n"),
                (MISSING, "int fixture_required(void) { return 0; }\n"),
            ],
            &[AMDHIP, MISSING],
            &[AMDHIP],
        );
        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect_err("any unresolved required dependency must fail readiness");
        assert!(
            error.contains(MISSING) || error.contains("not found") || error.contains("unresolved"),
            "diagnostic should identify the unresolved dependency: {error}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_rejects_cuda_contamination_in_resolved_elfs() {
        const AMDHIP: &str = "libamdhip64.so.7";
        const CUDA: &str = "libcudart.so.12";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0004");
        prepare_linkage_home(&home);

        let binary = compile_linkage_fixture(
            &prefix,
            "llama-server",
            &[
                (AMDHIP, "int fixture_hip(void) { return 0; }\n"),
                (CUDA, "int fixture_cuda(void) { return 0; }\n"),
            ],
            &[AMDHIP, CUDA],
            &[AMDHIP, CUDA],
        );
        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect_err("resolved CUDA-linked binaries must be rejected");
        assert!(
            error.contains("CUDA") || error.contains("cudart"),
            "diagnostic should identify CUDA contamination: {error}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_uses_managed_runtime_path_with_shell_special_home() {
        const AMDHIP: &str = "libamdhip64.so.7";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home with ' quote");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0005");
        prepare_linkage_home(&home);

        // The generation does not contain this provider. Only the managed
        // stack environment supplies it, and the home path exercises quoting
        // while the verifier sources ~/.mlstack_env.
        let binary = compile_linkage_fixture(
            &prefix,
            "llama-server",
            &[(AMDHIP, "int fixture_hip(void) { return 0; }\n")],
            &[AMDHIP],
            &[AMDHIP],
        );
        let managed_lib = home.join("managed runtime/lib with spaces");
        std::fs::create_dir_all(&managed_lib).unwrap();
        std::fs::rename(prefix.join("lib").join(AMDHIP), managed_lib.join(AMDHIP)).unwrap();
        let managed_relative = managed_lib.strip_prefix(&home).unwrap();
        std::fs::write(
            home.join(".mlstack_env"),
            format!("export LD_LIBRARY_PATH=\"$HOME/{}\"\n", managed_relative.display()),
        )
        .unwrap();

        super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect("a provider reachable through the managed stack environment should resolve");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_accepts_resolved_rocm_in_dlopen_backend() {
        const AMDHIP: &str = "libamdhip64.so.7";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0006");
        prepare_linkage_home(&home);

        // The executable itself is CPU-shaped; ggml loads its HIP backend at
        // runtime, so the verifier must inspect the sibling backend library.
        let binary = compile_linkage_fixture(&prefix, "llama-server", &[], &[], &[]);
        let lib_dir = prefix.join("lib");
        let provider = lib_dir.join(AMDHIP);
        std::fs::write(prefix.join("hip.c"), "int fixture_hip(void) { return 0; }\n").unwrap();
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(prefix.join("hip.c"))
            .arg(format!("-Wl,-soname,{AMDHIP}"))
            .arg("-o")
            .arg(&provider)
            .status()
            .expect("Linux linkage fixture requires a C compiler");
        assert!(status.success());

        let backend_src = prefix.join("backend.c");
        std::fs::write(&backend_src, "int fixture_backend(void) { return 0; }\n").unwrap();
        let backend = std::process::Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&backend_src)
            .arg("-L")
            .arg(&lib_dir)
            .arg("-Wl,--no-as-needed")
            .arg(format!("-l:{AMDHIP}"))
            .arg("-Wl,-soname,libggml-hip.so")
            .arg("-o")
            .arg(lib_dir.join("libggml-hip.so"))
            .status()
            .expect("Linux linkage fixture requires a C compiler");
        assert!(backend.success());

        super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect("the loaded HIP backend should prove resolved ROCm linkage");
    }


    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_rejects_ldd_failure_for_non_elf_file() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0007");
        prepare_linkage_home(&home);
        std::fs::create_dir_all(prefix.join("bin")).unwrap();
        std::fs::create_dir_all(prefix.join("lib")).unwrap();
        let binary = prefix.join("bin/llama-server");
        std::fs::write(&binary, "#!/bin/sh\nexit 0\n").unwrap();
        let mut permissions = std::fs::metadata(&binary).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&binary, permissions).unwrap();

        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect_err("ldd must not silently accept a non-ELF artifact");
        assert!(error.contains("ldd failed"), "unexpected diagnostic: {error}");
    }


    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_uses_generation_precedence_and_rejects_abi_version_mismatch() {
        const ROCM_SONAME: &str = "libamdhip64.so.7";
        const REQUIRED_VERSION: &str = "FIXTURE_1";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home with ' quote");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0008");
        let generation_lib = prefix.join("lib");
        let managed_lib = home.join("managed runtime/lib with spaces");
        let build = temp.path().join("build");
        std::fs::create_dir_all(&generation_lib).unwrap();
        std::fs::create_dir_all(&managed_lib).unwrap();
        std::fs::create_dir_all(&build).unwrap();

        // The binary asks for FIXTURE_1. The managed environment has a valid
        // provider, but the generation's same-SONAME provider is ABI-incompatible.
        // Because the public launcher puts generation/lib first, verification
        // must see that version mismatch instead of silently accepting the
        // managed provider that would shadow the generation's dependency.
        let consumer_source = build.join("consumer.c");
        std::fs::write(
            &consumer_source,
            "extern int fixture_abi(void);\nint main(void) { return fixture_abi(); }\n",
        )
        .unwrap();

        let compile_provider = |version: &str, output: &Path| {
            let source = build.join(format!("{version}.c"));
            let version_map = build.join(format!("{version}.map"));
            std::fs::write(&source, "int fixture_abi(void) { return 0; }\n").unwrap();
            std::fs::write(
                &version_map,
                format!("{version} {{ global: fixture_abi; }};\n"),
            )
            .unwrap();
            let status = std::process::Command::new("cc")
                .args(["-shared", "-fPIC"])
                .arg(&source)
                .arg(format!("-Wl,--version-script={}", version_map.display()))
                .arg(format!("-Wl,-soname,{ROCM_SONAME}"))
                .arg("-o")
                .arg(output)
                .status()
                .expect("Linux ABI fixture requires a C compiler");
            assert!(status.success());
        };

        let build_provider = build.join(ROCM_SONAME);
        compile_provider(REQUIRED_VERSION, &build_provider);
        let binary = prefix.join("bin/llama-server");
        std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
        let link = std::process::Command::new("cc")
            .arg(&consumer_source)
            .arg("-L")
            .arg(&build)
            .arg("-Wl,--no-as-needed")
            .arg(format!("-l:{ROCM_SONAME}"))
            .arg("-o")
            .arg(&binary)
            .status()
            .expect("Linux ABI fixture requires a C compiler");
        assert!(link.success());

        // The generation provider has the same SONAME but exports only FIXTURE_2.
        compile_provider("FIXTURE_2", &generation_lib.join(ROCM_SONAME));
        // The managed provider exports the required FIXTURE_1.
        compile_provider(REQUIRED_VERSION, &managed_lib.join(ROCM_SONAME));

        std::fs::write(
            home.join(".mlstack_env"),
            "export LD_LIBRARY_PATH=\"$HOME/managed runtime/lib with spaces\"\n",
        )
        .unwrap();

        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect_err("verification must use the launcher's generation-first SONAME selection");
        assert!(
            error.contains(REQUIRED_VERSION) || error.contains("not found"),
            "diagnostic should expose the incompatible versioned provider: {error}"
        );
    }


    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_checks_sibling_server_dependencies() {
        const AMDHIP: &str = "libamdhip64.so.7";
        const MISSING: &str = "libfixture-server-missing-99.so.0";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0009");
        prepare_linkage_home(&home);

        let cli = compile_linkage_fixture(
            &prefix,
            "llama-cli",
            &[(AMDHIP, "int fixture_hip(void) { return 0; }\n")],
            &[AMDHIP],
            &[AMDHIP],
        );
        let _server = compile_linkage_fixture(
            &prefix,
            "llama-server",
            &[
                (AMDHIP, "int fixture_hip(void) { return 0; }\n"),
                (MISSING, "int fixture_server(void) { return 0; }\n"),
            ],
            &[AMDHIP, MISSING],
            &[AMDHIP],
        );

        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &cli)
            .expect_err("a broken installed server must fail generation readiness");
        assert!(
            error.contains(MISSING) || error.contains("not found") || error.contains("unresolved"),
            "diagnostic should identify the server's missing dependency: {error}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn verify_binary_linkage_checks_sibling_benchmark_dependencies() {
        const AMDHIP: &str = "libamdhip64.so.7";
        const MISSING: &str = "libfixture-bench-missing-99.so.0";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0010");
        prepare_linkage_home(&home);

        let cli = compile_linkage_fixture(
            &prefix,
            "llama-cli",
            &[(AMDHIP, "int fixture_hip(void) { return 0; }\n")],
            &[AMDHIP],
            &[AMDHIP],
        );
        let _bench = compile_linkage_fixture(
            &prefix,
            "llama-bench",
            &[
                (AMDHIP, "int fixture_hip(void) { return 0; }\n"),
                (MISSING, "int fixture_bench(void) { return 0; }\n"),
            ],
            &[AMDHIP, MISSING],
            &[AMDHIP],
        );

        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &cli)
            .expect_err("a broken installed benchmark must fail generation readiness");
        assert!(
            error.contains(MISSING) || error.contains("not found") || error.contains("unresolved"),
            "diagnostic should identify the benchmark's missing dependency: {error}"
        );
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn verify_binary_linkage_rejects_dangling_hip_backend_symlink() {
        use std::os::unix::fs::symlink;

        const AMDHIP: &str = "libamdhip64.so.7";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join(".mlstack/components/llama-cpp/generations/g0011");
        prepare_linkage_home(&home);

        let cli = compile_linkage_fixture(
            &prefix,
            "llama-cli",
            &[(AMDHIP, "int fixture_hip(void) { return 0; }\n")],
            &[AMDHIP],
            &[AMDHIP],
        );
        symlink("missing-backend-target.so", prefix.join("lib/libggml-hip.so")).unwrap();

        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &cli)
            .expect_err("a dangling HIP backend pointer must not be treated as absent");
        assert!(
            error.contains("backend") || error.contains("not found") || error.contains("ldd"),
            "diagnostic should identify the broken backend: {error}"
        );
    }

    #[test]
    fn verify_binary_linkage_accepts_relative_hip_mapping_in_launcher_cwd() {
        use std::process::Command;

        const AMDHIP: &str = "libamdhip64.so.7";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home with ' quote");
        let prefix = home.join("generation");
        let managed_lib = home.join("relative libs");
        prepare_linkage_home(&home);
        std::fs::create_dir_all(&managed_lib).unwrap();
        let binary = compile_linkage_fixture(
            &prefix,
            "llama-cli",
            &[(AMDHIP, "int fixture_hip(void) { return 0; }\n")],
            &[AMDHIP],
            &[AMDHIP],
        );
        std::fs::rename(prefix.join("lib").join(AMDHIP), managed_lib.join(AMDHIP)).unwrap();
        std::fs::write(
            home.join(".mlstack_env"),
            "cd \"$HOME\" || exit 1\nexport LD_LIBRARY_PATH='relative libs'\n",
        )
        .unwrap();
        let trace = Command::new("ldd")
            .arg(&binary)
            .current_dir(&home)
            .env("LC_ALL", "C")
            .env("LD_LIBRARY_PATH", "relative libs")
            .output()
            .unwrap();
        assert!(trace.status.success());
        let trace = String::from_utf8_lossy(&trace.stdout);
        assert!(trace.contains("libamdhip64.so.7 => relative libs/libamdhip64.so.7 (0x"), "{trace}");
        assert!(Command::new(&binary)
            .current_dir(&home)
            .env("LD_LIBRARY_PATH", "relative libs")
            .status()
            .unwrap()
            .success());
        super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect("accept the actual relative mapping selected under the launcher's cwd");
    }

    #[test]
    fn verify_binary_linkage_rejects_hsa_only_without_hip_runtime() {
        const HSA: &str = "libhsa-runtime64.so.1";
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let prefix = home.join("generation");
        prepare_linkage_home(&home);
        let binary = compile_linkage_fixture(
            &prefix,
            "llama-cli",
            &[(HSA, "int cpu_fixture(void) { return 0; }\n")],
            &[HSA],
            &[HSA],
        );
        let error = super::super::verify_binary_linkage(home.to_str().unwrap(), &binary)
            .expect_err("a CPU ELF with HSA and no HIP runtime must not count as HIP");
        assert!(error.contains("ROCm/HIP linkage not found"), "{error}");
    }
